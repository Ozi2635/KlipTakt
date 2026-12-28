"""CPU-only, GPLv3-compatible Smart Reframing engine for 16:9 -> 9:16 vertical Shorts.
Uses OpenCV FaceDetectorYN (MIT-licensed YuNet ONNX) with zero GPU VRAM usage
(gracefully falls back to CascadeClassifier on OpenCV 4.x if ONNX is unavailable).

Supports three framing modes:
- center:        Static 9:16 center crop (zero extra analysis).
- podcast:       Single-face deadzone tracking + multi-face active speaker detection
                 (lower-35% mouth/chin motion absdiff sliding window), hard scene-cut
                 min_hold reset (zero post-cut lag), and static web-poster filtering.
- split_facecam: Scene-based hybrid layout:
                   * Type A (studio_full):   Large centered speaker -> 9:16 full-screen
                   * Type B (split_facecam): Screen + corner facecam -> top 1080x1180
                                             blurred-fit full-width screen + bottom 1080x740
                                             static median facecam + 4px divider
                   * Type C (screen_fit):    Faceless screen / B-roll -> full-width 16:9
                                             over darkened blurred 1080x1920 background
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import subprocess
import threading
from typing import Callable

import numpy as np

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.cancellation import (
    OperationCancelled,
    check_cancelled,
    get_active_controller,
    wait_proc_cancellable,
)

logger = logging.getLogger(__name__)
YUNET_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"


@dataclass
class FacecamLayout:
    """Static corner facecam layout for 9:16 split-screen Shorts."""

    cam_box: tuple[int, int, int, int]  # (x, y, w, h) in source pixels, even dimensions
    corner: str  # "bottom_left" | "bottom_right" | "top_left" | "top_right"
    main_crop_x: float  # Normalized center for top main screen (shifted away from facecam)
    coverage_ratio: float


@dataclass(frozen=True)
class CornerAnchor:
    """Clip-wide locked corner facecam anchor with static median bounding box."""

    corner: str  # "bottom_left" | "bottom_right" | "top_left" | "top_right"
    face_box_norm: tuple[float, float, float, float]  # median (xn, yn, wn, hn)
    cam_box: tuple[int, int, int, int]  # static even-px source crop box
    main_crop_x: float
    confirmed_duration_sec: float


@dataclass(frozen=True)
class FrameFaceObservation:
    """Per-frame Pass-1 observation for deterministic two-pass hybrid layout decisions."""

    frame_idx: int
    time_sec: float
    is_scene_cut: bool = False
    studio_face: tuple[float, float, float] | None = None  # (cx, cy, hn)
    corner_boxes: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    corner_roi_motion: dict[str, float] = field(default_factory=dict)


@dataclass
class ReframeShot:
    """A single camera shot relative to a Short clip (0.0..clip_duration)."""

    start_sec: float
    end_sec: float
    crop_x: float  # Normalized horizontal center (0.0 = far left, 0.5 = center, 1.0 = far right)
    layout_type: str = "studio_full"  # "studio_full" | "split_facecam" | "screen_fit"
    cam_box: tuple[int, int, int, int] | None = None
    corner: str | None = None
    face_low: bool = False
    content_box: tuple[int, int, int, int] | None = None  # (x, y, w, h) source px, even dims

    @property
    def duration_sec(self) -> float:
        return round(self.end_sec - self.start_sec, 3)


def recommended_subtitle_margin_v(
    shots: list[ReframeShot] | None,
    default_margin_v: int = 520,
) -> int:
    """Choose a safe .ass MarginV so subtitles never cover facecam or low faces."""
    if not shots:
        return default_margin_v
    if any(s.layout_type in ("split_facecam", "screen_fit") for s in shots):
        # Safe zone: right above 500px bottom facecam (Type B) and cleanly below 16:9 card (y=480..1088, Type C)
        return max(int(default_margin_v), 555)
    if any(s.face_low for s in shots):
        return max(int(default_margin_v), 760)
    return int(default_margin_v)


def _crop_center_bounds(src_width: int, src_height: int) -> tuple[float, float]:
    """Return valid [min_cx, max_cx] so a 9:16 crop never exceeds source frame edges."""
    if src_width <= 0 or src_height <= 0 or src_width <= src_height:
        return 0.5, 0.5
    crop_w_norm = (src_height * (9.0 / 16.0)) / float(src_width)
    half = min(0.5, crop_w_norm / 2.0)
    return half, 1.0 - half


def _clamp_cx(cx: float, min_cx: float, max_cx: float) -> float:
    return max(min_cx, min(max_cx, cx))


def _is_scene_cut(prev_frame: np.ndarray, cur_frame: np.ndarray) -> bool:
    """Detect hard scene cuts using mean pixel difference and coarse 16-bin RGB histogram L1."""
    if prev_frame.shape != cur_frame.shape:
        return True
    diff = float(np.mean(np.abs(cur_frame.astype(np.float32) - prev_frame.astype(np.float32))))
    if diff >= 28.0:
        return True
    hist_l1 = 0.0
    for ch in range(3):
        h1, _ = np.histogram(prev_frame[:, :, ch], bins=16, range=(0, 256), density=False)
        h2, _ = np.histogram(cur_frame[:, :, ch], bins=16, range=(0, 256), density=False)
        s1 = float(h1.sum()) or 1.0
        s2 = float(h2.sum()) or 1.0
        hist_l1 += float(np.sum(np.abs(h1 / s1 - h2 / s2)))
    return (hist_l1 / 3.0) >= 0.55


def _is_high_text_ui_screen(frame: np.ndarray) -> bool:
    """Lightweight edge-density check to detect busy web/browser/text UI screens."""
    gray = (
        0.299 * frame[:, :, 0].astype(np.float32)
        + 0.587 * frame[:, :, 1].astype(np.float32)
        + 0.114 * frame[:, :, 2].astype(np.float32)
    )
    dx = float(np.mean(np.abs(np.diff(gray, axis=1))))
    dy = float(np.mean(np.abs(np.diff(gray, axis=0))))
    return (dx + dy) >= 18.0


def _build_default_face_detector() -> Callable[[np.ndarray], list[tuple[int, int, int, int]]] | None:
    """Create a CPU-only OpenCV face detector (YuNet ONNX preferred, Haar fallback for OpenCV 4.x)."""
    try:
        import cv2
    except ImportError:
        return None

    if hasattr(cv2, "FaceDetectorYN") and YUNET_MODEL_PATH.is_file():
        detector = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL_PATH),
            "",
            (320, 320),
            score_threshold=0.65,
            nms_threshold=0.3,
            top_k=10,
        )

        def _detect_yunet(frame_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
            h, w, _ = frame_rgb.shape
            detector.setInputSize((w, h))
            bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            _, faces = detector.detect(bgr)
            if faces is None or len(faces) == 0:
                return []
            boxes: list[tuple[int, int, int, int]] = []
            for f in faces:
                x, y, bw, bh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
                x = max(0, x)
                y = max(0, y)
                bw = min(w - x, max(0, bw))
                bh = min(h - y, max(0, bh))
                if bw >= 18 and bh >= 18:
                    boxes.append((x, y, bw, bh))
            return boxes

        return _detect_yunet

    # OpenCV 4.x Haar fallback (if available)
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        xml_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if xml_path.is_file():
            cascade = cv2.CascadeClassifier(str(xml_path))

            def _detect_haar(frame_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
                gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
                found = cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.15,
                    minNeighbors=4,
                    minSize=(28, 28),
                )
                return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in found]

            return _detect_haar

    return None


def _extract_mouth_patch(frame_rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Extract the lower 35% (mouth/chin) region as a tiny 32x16 grayscale float32 patch."""
    x, y, bw, bh = box
    fh, fw, _ = frame_rgb.shape
    my0 = max(0, min(fh - 1, y + int(bh * 0.65)))
    my1 = max(my0 + 1, min(fh, y + bh))
    mx0 = max(0, min(fw - 1, x + int(bw * 0.15)))
    mx1 = max(mx0 + 1, min(fw, x + int(bw * 0.85)))
    crop = frame_rgb[my0:my1, mx0:mx1]
    if crop.size == 0:
        return None
    gray = (
        0.299 * crop[:, :, 0].astype(np.float32)
        + 0.587 * crop[:, :, 1].astype(np.float32)
        + 0.114 * crop[:, :, 2].astype(np.float32)
    )
    ys = np.linspace(0, gray.shape[0] - 1, 16).astype(np.int32)
    xs = np.linspace(0, gray.shape[1] - 1, 32).astype(np.int32)
    return gray[np.ix_(ys, xs)]


def _decode_clip_frames(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    src_width: int,
    src_height: int,
    sample_fps: float,
) -> list[np.ndarray]:
    dur = round(max(0.1, float(end_sec) - float(start_sec)), 3)
    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    out_w = 480
    out_h = max(2, int(round(out_w * (src_height / float(max(1, src_width))))))
    if out_h % 2 == 1:
        out_h += 1
    frame_size = out_w * out_h * 3

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-ss",
        f"{max(0.0, float(start_sec)):.3f}",
        "-i",
        str(video_path.resolve()),
        "-t",
        f"{dur:.3f}",
        "-vf",
        f"scale={out_w}:{out_h},fps={sample_fps}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    ctrl = get_active_controller()
    check_cancelled("smart_reframe", ctrl)
    chunks: list[bytes] = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=SUBPROCESS_FLAGS,
    )
    if ctrl is not None:
        ctrl.register_proc(proc)

    def _drain_stdout() -> None:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_size * 4)
            if not buf:
                break
            chunks.append(buf)

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()
    try:
        ret = wait_proc_cancellable(
            proc,
            timeout_sec=120,
            stage="smart_reframe",
            controller=ctrl,
        )
    except OperationCancelled:
        reader.join(timeout=1.0)
        raise
    except subprocess.TimeoutExpired:
        reader.join(timeout=1.0)
        return []
    finally:
        if ctrl is not None:
            ctrl.unregister_proc(proc)
    reader.join(timeout=2.0)

    raw = b"".join(chunks)
    if ret != 0 or len(raw) < frame_size:
        return []

    n_frames = len(raw) // frame_size
    return [
        np.frombuffer(raw[i * frame_size : (i + 1) * frame_size], dtype=np.uint8).reshape(
            (out_h, out_w, 3)
        )
        for i in range(n_frames)
    ]


def _ensure_face_safe_cx(
    cx: float,
    face_left: float,
    face_right: float,
    min_cx: float,
    max_cx: float,
    crop_w_norm: float,
    margin_ratio: float = 0.12,
) -> float:
    """Keep a single speaker's face box strictly inside the 9:16 crop with inner edge margin."""
    half_crop = crop_w_norm / 2.0
    margin = margin_ratio * crop_w_norm
    lo_safe = face_right - half_crop + margin
    hi_safe = face_left + half_crop - margin
    if lo_safe <= hi_safe:
        cx = max(lo_safe, min(hi_safe, cx))
    else:
        cx = 0.5 * (face_left + face_right)
    return _clamp_cx(cx, min_cx, max_cx)


def analyze_frames_for_reframe(
    frames_rgb: list[np.ndarray],
    src_width: int,
    src_height: int,
    clip_duration: float,
    sample_fps: float = 4.0,
    min_hold_sec: float = 2.2,
    deadzone: float = 0.04,
    face_detector: Callable[[np.ndarray], list[tuple[int, int, int, int]]] | None = None,
) -> list[ReframeShot]:
    """Compute hard-cut horizontal crop shots for Podcast mode.
    Includes instant min_hold reset on hard scene cuts, static/tiny web-poster filtering,
    and expanded deadzone + outlier rejection + face-edge safety lock for single-speaker scenes.
    """
    dur = round(max(0.1, float(clip_duration)), 3)
    if not frames_rgb or src_width <= src_height:
        return [ReframeShot(0.0, dur, 0.5)]

    detector = face_detector if face_detector is not None else _build_default_face_detector()
    if detector is None:
        return [ReframeShot(0.0, dur, 0.5)]

    min_cx, max_cx = _crop_center_bounds(src_width, src_height)
    crop_w_norm = min(1.0, (src_height * (9.0 / 16.0)) / float(src_width))
    half_crop = crop_w_norm / 2.0
    single_deadzone = max(deadzone, 0.22 * crop_w_norm)
    edge_margin = 0.12 * crop_w_norm
    window_len = max(2, int(round(sample_fps * 0.6)))  # ~0.6s sliding window

    # Pre-partition frames into hard scene segments and cache detections once per frame
    all_boxes: list[list[tuple[int, int, int, int]]] = []
    scene_ranges: list[tuple[int, int]] = []
    seg_start = 0
    for idx, frame in enumerate(frames_rgb):
        check_cancelled("smart_reframe")
        if idx > 0 and _is_scene_cut(frames_rgb[idx - 1], frame):
            scene_ranges.append((seg_start, idx))
            seg_start = idx
        all_boxes.append(detector(frame))
    scene_ranges.append((seg_start, len(frames_rgb)))

    tracks: list[dict] = []
    active_cx = _clamp_cx(0.5, min_cx, max_cx)
    last_switch_t = -min_hold_sec
    decisions: list[tuple[float, float, bool]] = []  # (t_cur, crop_x, face_low)

    for s_i, e_i in scene_ranges:
        # Classify scene: single-speaker if >= 70% of frames with faces contain only 1 valid face
        detected_frames = 0
        single_face_frames = 0
        for fi in range(s_i, e_i):
            fh_i = frames_rgb[fi].shape[0]
            valid_count = sum(1 for (_, _, _, bh) in all_boxes[fi] if (bh / float(max(1, fh_i))) >= 0.14)
            if valid_count >= 1:
                detected_frames += 1
                if valid_count == 1:
                    single_face_frames += 1
        is_single_speaker_scene = (
            detected_frames > 0 and (single_face_frames / float(detected_frames)) >= 0.70
        )

        # Per-scene state (instant hard-cut reset of min_hold and speaker tracking)
        tracks.clear()
        primary_cx: float | None = None
        primary_h_ratio: float | None = None
        pending_outlier: dict | None = None

        for idx in range(s_i, e_i):
            check_cancelled("smart_reframe")
            frame = frames_rgb[idx]
            t_cur = min(dur, idx / float(sample_fps))
            fh, fw, _ = frame.shape
            scene_cut = idx == s_i and idx > 0
            if scene_cut:
                last_switch_t = t_cur - min_hold_sec

            boxes = all_boxes[idx]
            busy_ui = _is_high_text_ui_screen(frame)

            # Each candidate: (clamped_cx, activity, raw_cy, raw_cx, face_left, face_right, h_ratio)
            frame_candidates: list[tuple[float, float, float, float, float, float, float]] = []
            used_tracks: set[int] = set()

            for box in boxes:
                x, y, bw, bh = box
                h_ratio = bh / float(max(1, fh))
                # Reject tiny background / thumbnail faces outright
                if h_ratio < 0.14:
                    continue

                raw_cx = (x + bw / 2.0) / float(max(1, fw))
                raw_cy = (y + bh / 2.0) / float(max(1, fh))
                face_left = max(0.0, x / float(max(1, fw)))
                face_right = min(1.0, (x + bw) / float(max(1, fw)))
                cx = _clamp_cx(raw_cx, min_cx, max_cx)
                patch = _extract_mouth_patch(frame, box)

                best_ti: int | None = None
                best_dist = 0.15
                for ti, tr in enumerate(tracks):
                    if ti in used_tracks:
                        continue
                    d = abs(raw_cx - tr["raw_cx"])
                    if d < best_dist:
                        best_dist = d
                        best_ti = ti

                if best_ti is not None:
                    tr = tracks[best_ti]
                    used_tracks.add(best_ti)
                    diff = 0.0
                    if patch is not None and tr["patch"] is not None:
                        diff = float(np.mean(np.abs(patch - tr["patch"])))
                    tr["raw_cx"] = raw_cx
                    tr["cx"] = cx
                    tr["patch"] = patch
                    tr["last_seen"] = idx
                    tr["history"].append(diff)
                    if len(tr["history"]) > window_len:
                        tr["history"].pop(0)
                    act = float(sum(tr["history"]) / len(tr["history"]))
                else:
                    tracks.append(
                        {
                            "raw_cx": raw_cx,
                            "cx": cx,
                            "patch": patch,
                            "history": [0.0],
                            "last_seen": idx,
                        }
                    )
                    used_tracks.add(len(tracks) - 1)
                    act = 0.0

                # Filter static poster faces on dense browser/UI B-roll screens
                if h_ratio < 0.19 and busy_ui and act < 0.6:
                    continue

                frame_candidates.append((cx, act, raw_cy, raw_cx, face_left, face_right, h_ratio))

            stale_cutoff = idx - int(round(sample_fps * 2.0))
            tracks = [tr for tr in tracks if tr["last_seen"] >= stale_cutoff]

            is_first_of_scene = idx == s_i
            target_cx = active_cx
            cur_face_low = False

            if is_single_speaker_scene:
                active_cand: tuple[float, float, float, float, float, float, float] | None = None
                if frame_candidates:
                    if primary_cx is None or primary_h_ratio is None:
                        active_cand = max(frame_candidates, key=lambda item: item[6])
                        primary_cx = active_cand[3]
                        primary_h_ratio = active_cand[6]
                    else:
                        near_primary = [c for c in frame_candidates if abs(c[3] - primary_cx) <= 0.20]
                        far_outliers = [c for c in frame_candidates if abs(c[3] - primary_cx) > 0.20]
                        if near_primary:
                            pending_outlier = None
                            active_cand = min(near_primary, key=lambda c: (abs(c[3] - primary_cx), -c[6]))
                            primary_cx = 0.8 * primary_cx + 0.2 * active_cand[3]
                            primary_h_ratio = 0.8 * primary_h_ratio + 0.2 * active_cand[6]
                        elif far_outliers:
                            cand = max(far_outliers, key=lambda item: item[6])
                            size_ok = cand[6] >= primary_h_ratio * 0.72
                            if (
                                size_ok
                                and pending_outlier is not None
                                and abs(cand[3] - pending_outlier["raw_cx"]) <= 0.12
                                and (idx - pending_outlier["last_idx"]) <= 1
                            ):
                                pending_outlier["last_idx"] = idx
                                pending_outlier["raw_cx"] = cand[3]
                                if (t_cur - pending_outlier["start_t"]) >= 0.5:
                                    active_cand = cand
                                    primary_cx = cand[3]
                                    primary_h_ratio = cand[6]
                                    pending_outlier = None
                            elif size_ok:
                                pending_outlier = {
                                    "raw_cx": cand[3],
                                    "start_t": t_cur,
                                    "last_idx": idx,
                                }
                            else:
                                pending_outlier = None
                else:
                    pending_outlier = None

                if active_cand is not None:
                    cand_cx, _, cand_cy, cand_raw_cx, f_left, f_right, _ = active_cand
                    cur_face_low = cand_cy >= 0.55
                    safe_cx = _ensure_face_safe_cx(
                        cand_cx,
                        f_left,
                        f_right,
                        min_cx,
                        max_cx,
                        crop_w_norm,
                        margin_ratio=0.12,
                    )
                    edge_breach = (
                        f_left < (active_cx - half_crop + edge_margin)
                        or f_right > (active_cx + half_crop - edge_margin)
                    )
                    if is_first_of_scene or edge_breach:
                        target_cx = safe_cx
                    elif abs(cand_raw_cx - active_cx) >= single_deadzone and (t_cur - last_switch_t) >= min_hold_sec:
                        target_cx = safe_cx
                    else:
                        target_cx = active_cx
                elif is_first_of_scene:
                    target_cx = 0.5
                else:
                    # Keep steady on transient missed/rejected outlier frames
                    target_cx = active_cx

                if is_first_of_scene:
                    active_cx = round(target_cx, 4)
                    last_switch_t = t_cur
                elif abs(target_cx - active_cx) >= 0.005:
                    active_cx = round(target_cx, 4)
                    last_switch_t = t_cur
            else:
                if len(frame_candidates) == 0:
                    if is_first_of_scene or (t_cur - last_switch_t) >= min_hold_sec:
                        target_cx = 0.5
                elif len(frame_candidates) == 1:
                    cand_cx, _, cand_cy, _, _, _, _ = frame_candidates[0]
                    cur_face_low = cand_cy >= 0.55
                    if is_first_of_scene:
                        target_cx = cand_cx
                    elif abs(cand_cx - active_cx) >= deadzone and (t_cur - last_switch_t) >= min_hold_sec:
                        target_cx = cand_cx
                else:
                    best_cx, best_act, best_cy, _, _, _, _ = max(
                        frame_candidates, key=lambda item: item[1]
                    )
                    cur_face_low = best_cy >= 0.55
                    cur_act = 0.0
                    for cx_i, act_i, _, _, _, _, _ in frame_candidates:
                        if abs(cx_i - active_cx) < deadzone * 2.0:
                            cur_act = max(cur_act, act_i)
                    if is_first_of_scene:
                        target_cx = best_cx
                    elif (
                        (t_cur - last_switch_t) >= min_hold_sec
                        and abs(best_cx - active_cx) >= deadzone
                        and best_act > (cur_act * 1.15 + 0.5)
                    ):
                        target_cx = best_cx

                if is_first_of_scene:
                    active_cx = round(target_cx, 4)
                    last_switch_t = t_cur
                elif abs(target_cx - active_cx) >= deadzone:
                    active_cx = round(target_cx, 4)
                    last_switch_t = t_cur

            decisions.append((t_cur, active_cx, cur_face_low))

    shots: list[ReframeShot] = []
    cur_start = 0.0
    cur_cx = decisions[0][1]
    cur_low = decisions[0][2]
    for t_cur, cx, f_low in decisions[1:]:
        if abs(cx - cur_cx) >= 0.005:
            shots.append(
                ReframeShot(round(cur_start, 3), round(t_cur, 3), cur_cx, "studio_full", None, None, cur_low)
            )
            cur_start = t_cur
            cur_cx = cx
            cur_low = f_low
        else:
            cur_low = cur_low or f_low
    shots.append(
        ReframeShot(round(cur_start, 3), dur, cur_cx, "studio_full", None, None, cur_low)
    )

    if len(shots) >= 2 and shots[-1].duration_sec < 0.8:
        prev = shots[-2]
        shots[-2] = ReframeShot(
            prev.start_sec, shots[-1].end_sec, prev.crop_x, prev.layout_type, prev.cam_box, prev.corner, prev.face_low or shots[-1].face_low
        )
        shots.pop()

    cleaned = [s for s in shots if s.end_sec > s.start_sec]
    return cleaned if cleaned else [ReframeShot(0.0, dur, 0.5)]


def compute_reframe_shots(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    src_width: int,
    src_height: int,
    framing_mode: str = "center",
    sample_fps: float = 4.0,
    min_hold_sec: float = 2.2,
    deadzone: float = 0.04,
) -> list[ReframeShot]:
    """Decode ONLY [start_sec, end_sec] at 4 FPS on CPU and compute vertical crop shots."""
    dur = round(max(0.1, float(end_sec) - float(start_sec)), 3)
    if framing_mode != "podcast" or src_width <= src_height or dur <= 0.1 or not video_path.is_file():
        return [ReframeShot(0.0, dur, 0.5)]

    if _build_default_face_detector() is None:
        return [ReframeShot(0.0, dur, 0.5)]

    frames = _decode_clip_frames(video_path, start_sec, end_sec, src_width, src_height, sample_fps)
    if not frames:
        return [ReframeShot(0.0, dur, 0.5)]

    return analyze_frames_for_reframe(
        frames_rgb=frames,
        src_width=src_width,
        src_height=src_height,
        clip_duration=dur,
        sample_fps=sample_fps,
        min_hold_sec=min_hold_sec,
        deadzone=deadzone,
    )


def _classify_corner(cx: float, cy: float, wn: float, hn: float) -> str | None:
    """Return corner name if face is small/medium and inside one of the 4 corner/edge facecam zones."""
    if wn > 0.30 or hn > 0.26:
        return None
    if cx < 0.36 and cy < 0.45:
        return "top_left"
    if cx > 0.64 and cy < 0.45:
        return "top_right"
    if cx < 0.36 and cy > 0.52:
        return "bottom_left"
    if cx > 0.64 and cy > 0.52:
        return "bottom_right"
    return None


def _build_cam_box(
    med_x: float,
    med_y: float,
    med_w: float,
    med_h: float,
    src_width: int,
    src_height: int,
    target_aspect: float = 1.25,
) -> tuple[int, int, int, int]:
    fx = med_x * src_width
    fy = med_y * src_height
    fw_px = med_w * src_width
    fh_px = med_h * src_height

    cam_h = min(src_height * 0.44, max(fh_px * 2.25, 150.0))
    cam_w = min(src_width * 0.34, cam_h * target_aspect)
    cam_h = min(cam_h, cam_w / target_aspect)

    fcx = fx + fw_px / 2.0
    cam_y = fy - 0.45 * fh_px
    cam_x = fcx - cam_w / 2.0

    cam_w_i = max(64, int(cam_w) & ~1)
    cam_h_i = max(64, int(cam_h) & ~1)
    cam_w_i = min(cam_w_i, src_width & ~1)
    cam_h_i = min(cam_h_i, src_height & ~1)
    cam_x_i = int(round(max(0.0, min(float(src_width - cam_w_i), cam_x)))) & ~1
    cam_y_i = int(round(max(0.0, min(float(src_height - cam_h_i), cam_y)))) & ~1
    return cam_x_i, cam_y_i, cam_w_i, cam_h_i


def analyze_frames_for_facecam(
    frames_rgb: list[np.ndarray],
    src_width: int,
    src_height: int,
    min_consistency: float = 0.45,
    face_detector: Callable[[np.ndarray], list[tuple[int, int, int, int]]] | None = None,
) -> tuple[FacecamLayout | None, bool]:
    """Detect a consistent corner facecam box across sampled RGB frames.
    Returns (FacecamLayout | None, had_any_face).
    """
    if not frames_rgb or src_width <= src_height or src_width <= 0 or src_height <= 0:
        return None, False

    detector = face_detector if face_detector is not None else _build_default_face_detector()
    if detector is None:
        return None, False

    corner_hits: dict[str, list[tuple[float, float, float, float]]] = {
        "top_left": [],
        "top_right": [],
        "bottom_left": [],
        "bottom_right": [],
    }
    had_any_face = False

    for frame in frames_rgb:
        check_cancelled("smart_reframe")
        fh, fw, _ = frame.shape
        boxes = detector(frame)
        if boxes:
            had_any_face = True
        per_frame_seen: set[str] = set()
        for x, y, bw, bh in boxes:
            xn = x / float(max(1, fw))
            yn = y / float(max(1, fh))
            wn = bw / float(max(1, fw))
            hn = bh / float(max(1, fh))
            cx = xn + wn / 2.0
            cy = yn + hn / 2.0
            corner = _classify_corner(cx, cy, wn, hn)
            if corner is not None and corner not in per_frame_seen:
                corner_hits[corner].append((xn, yn, wn, hn))
                per_frame_seen.add(corner)

    best_corner = max(corner_hits.keys(), key=lambda c: len(corner_hits[c]))
    best_list = corner_hits[best_corner]
    coverage = len(best_list) / float(len(frames_rgb))

    if coverage < min_consistency or not best_list:
        return None, had_any_face

    med_x, med_y, med_w, med_h = (float(v) for v in np.median(np.array(best_list, dtype=np.float32), axis=0))
    cam_box = _build_cam_box(med_x, med_y, med_w, med_h, src_width, src_height)

    min_cx, max_cx = _crop_center_bounds(src_width, src_height)
    raw_main_cx = 0.56 if best_corner.endswith("_left") else 0.44
    main_crop_x = round(_clamp_cx(raw_main_cx, min_cx, max_cx), 4)

    return (
        FacecamLayout(
            cam_box=cam_box,
            corner=best_corner,
            main_crop_x=main_crop_x,
            coverage_ratio=round(coverage, 3),
        ),
        had_any_face,
    )


def detect_facecam_layout(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    src_width: int,
    src_height: int,
    sample_fps: float = 2.5,
    min_consistency: float = 0.45,
) -> tuple[FacecamLayout | None, bool]:
    """Decode ONLY [start_sec, end_sec] at 2-3 FPS on CPU and detect a corner facecam box."""
    if src_width <= src_height or end_sec <= start_sec or not video_path.is_file():
        return None, False
    if _build_default_face_detector() is None:
        return None, False
    frames = _decode_clip_frames(video_path, start_sec, end_sec, src_width, src_height, sample_fps)
    if not frames:
        return None, False
    return analyze_frames_for_facecam(
        frames_rgb=frames,
        src_width=src_width,
        src_height=src_height,
        min_consistency=min_consistency,
    )


def _extract_face_patch(frame_rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Extract the full face box as a tiny 32x32 grayscale float32 patch for liveness check."""
    x, y, bw, bh = box
    fh, fw, _ = frame_rgb.shape
    x0 = max(0, min(fw - 1, x))
    y0 = max(0, min(fh - 1, y))
    x1 = max(x0 + 1, min(fw, x + bw))
    y1 = max(y0 + 1, min(fh, y + bh))
    crop = frame_rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    gray = (
        0.299 * crop[:, :, 0].astype(np.float32)
        + 0.587 * crop[:, :, 1].astype(np.float32)
        + 0.114 * crop[:, :, 2].astype(np.float32)
    )
    ys = np.linspace(0, gray.shape[0] - 1, 32).astype(np.int32)
    xs = np.linspace(0, gray.shape[1] - 1, 32).astype(np.int32)
    return gray[np.ix_(ys, xs)]


def _rect_overlap_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def compute_content_roi(
    frames_rgb: list[np.ndarray],
    src_width: int,
    src_height: int,
    cam_box: tuple[int, int, int, int] | None = None,
    min_zoom: float = 1.20,
    max_zoom: float = 2.25,
    target_aspect_range: tuple[float, float] = (0.763, 0.86),
) -> tuple[int, int, int, int]:
    """Select a static, jitter-free full-bleed crop box (x, y, w, h) in source pixels
    using a horizontal sliding window inside the safe vertical band [0.07*H, 0.90*H].

    Locks the window aspect ratio to [0.763, 0.86] (matching the 1080x1416 top panel)
    so zero blurred letterbox gaps appear, and maximizes 3.0x temporal activity +
    1.0x edge energy while masking cam_box (+15%) and penalizing outer 12% edges.
    """
    sw = max(64, int(src_width))
    sh = max(64, int(src_height))
    min_ar, max_ar = float(target_aspect_range[0]), float(target_aspect_range[1])

    y_top = (int(round(sh * 0.07)) + 1) & ~1
    y_bot = int(round(sh * 0.90)) & ~1
    if y_bot - y_top < 64:
        y_top = 0
        y_bot = sh & ~1
    usable_h = max(64, (y_bot - y_top) & ~1)

    target_ar = max(min_ar, min(max_ar, 0.80))
    crop_h = usable_h
    crop_w = max(64, min(sw & ~1, int(round(crop_h * target_ar)) & ~1))

    centered_x = max(0, ((sw - crop_w) // 2) & ~1)
    if not frames_rgb:
        return centered_x, y_top, crop_w, crop_h

    # Sample up to 24 evenly spaced frames and downsample to low-res grayscale (rw <= 320)
    if len(frames_rgb) > 24:
        sample_idxs = np.linspace(0, len(frames_rgb) - 1, 24).astype(np.int32)
        sampled = [frames_rgb[int(i)] for i in sample_idxs]
    else:
        sampled = frames_rgb

    fh0, fw0, _ = sampled[0].shape
    rw = min(320, max(16, fw0))
    rh = max(16, int(round(rw * (fh0 / float(max(1, fw0))))))
    ys = np.linspace(0, fh0 - 1, rh).astype(np.int32)
    xs = np.linspace(0, fw0 - 1, rw).astype(np.int32)

    grays: list[np.ndarray] = []
    for fr in sampled:
        if fr.shape[0] != fh0 or fr.shape[1] != fw0:
            ry = np.linspace(0, fr.shape[0] - 1, rh).astype(np.int32)
            rx = np.linspace(0, fr.shape[1] - 1, rw).astype(np.int32)
            sub = fr[np.ix_(ry, rx)]
        else:
            sub = fr[np.ix_(ys, xs)]
        g = (
            0.299 * sub[:, :, 0].astype(np.float32)
            + 0.587 * sub[:, :, 1].astype(np.float32)
            + 0.114 * sub[:, :, 2].astype(np.float32)
        )
        grays.append(g)

    # Mask top 7%, bottom 10%, and cam_box (+15% safety margin)
    mask = np.ones((rh, rw), dtype=np.float32)
    top_cut = int(round(rh * 0.07))
    bot_cut = int(round(rh * 0.90))
    mask[:top_cut, :] = 0.0
    mask[bot_cut:, :] = 0.0

    if cam_box is not None:
        cbx, cby, cbw, cbh = (float(v) for v in cam_box)
        pad_x = cbw * 0.15
        pad_y = cbh * 0.15
        mx0 = max(0, int(np.floor(((cbx - pad_x) / float(sw)) * rw)))
        my0 = max(0, int(np.floor(((cby - pad_y) / float(sh)) * rh)))
        mx1 = min(rw, int(np.ceil(((cbx + cbw + pad_x) / float(sw)) * rw)))
        my1 = min(rh, int(np.ceil(((cby + cbh + pad_y) / float(sh)) * rh)))
        if mx1 > mx0 and my1 > my0:
            mask[my0:my1, mx0:mx1] = 0.0

    # Dual signal maps
    edge_accum = np.zeros((rh, rw), dtype=np.float32)
    for g in grays:
        gx = np.zeros_like(g)
        gy = np.zeros_like(g)
        gx[:, :-1] = np.abs(np.diff(g, axis=1))
        gy[:-1, :] = np.abs(np.diff(g, axis=0))
        edge_accum += gx + gy
    edge_energy = (edge_accum / float(len(grays))) * mask

    temporal_diff = np.zeros((rh, rw), dtype=np.float32)
    if len(grays) >= 2:
        diff_accum = np.zeros((rh, rw), dtype=np.float32)
        for i in range(1, len(grays)):
            diff_accum += np.abs(grays[i] - grays[i - 1])
        temporal_diff = (diff_accum / float(len(grays) - 1)) * mask

    def _norm_map(arr: np.ndarray) -> np.ndarray:
        nz = arr[arr > 0]
        if nz.size == 0:
            return np.zeros_like(arr)
        ref = float(np.percentile(nz, 99))
        if ref <= 1e-6:
            ref = float(np.max(nz))
        if ref <= 1e-6:
            return np.zeros_like(arr)
        return np.clip(arr / ref, 0.0, 1.0)

    norm_edge = _norm_map(edge_energy)
    norm_act = _norm_map(temporal_diff) if float(np.max(temporal_diff)) >= 4.0 else np.zeros_like(norm_edge)
    score_map = (3.0 * norm_act + 1.0 * norm_edge) * mask

    # Penalize outer 12% side strips (static banners / sidebars / thumbnails)
    edge_strip = max(1, int(round(rw * 0.12)))
    score_map[:, :edge_strip] *= 0.25
    score_map[:, rw - edge_strip :] *= 0.25

    # Gentle horizontal center prior
    u = np.linspace(0.0, 1.0, rw, dtype=np.float32)
    center_w = 0.75 + 0.25 * (1.0 - ((2.0 * u - 1.0) ** 2))
    score_map *= center_w[np.newaxis, :]

    y_top_r = max(0, min(rh - 1, top_cut))
    y_bot_r = max(y_top_r + 1, min(rh, bot_cut))
    col_scores = np.sum(score_map[y_top_r:y_bot_r, :], axis=0)

    if float(np.sum(col_scores)) <= 1e-6:
        return centered_x, y_top, crop_w, crop_h

    win_w_r = max(1, min(rw, int(round((crop_w / float(sw)) * rw))))
    prefix = np.concatenate(([0.0], np.cumsum(col_scores, dtype=np.float64)))
    raw_win_scores = prefix[win_w_r:] - prefix[: rw - win_w_r + 1]
    max_raw = float(np.max(raw_win_scores)) if raw_win_scores.size else 0.0

    if max_raw <= 1e-6:
        return centered_x, y_top, crop_w, crop_h

    best_x_r = 0
    best_score = -1e18
    cb_area = float(cam_box[2] * cam_box[3]) if (cam_box is not None and cam_box[2] > 0 and cam_box[3] > 0) else 0.0

    for x_r in range(len(raw_win_scores)):
        s_val = float(raw_win_scores[x_r])
        if cam_box is not None and cb_area > 0.0:
            cand_x_src = (x_r / float(rw)) * sw
            ov = _rect_overlap_area((cand_x_src, float(y_top), float(crop_w), float(crop_h)), tuple(float(v) for v in cam_box))
            if ov > 0.0:
                s_val -= 0.35 * max_raw * (ov / cb_area)
        if s_val > best_score:
            best_score = s_val
            best_x_r = x_r

    x_src = int(round((best_x_r / float(rw)) * sw)) & ~1
    x_src = max(0, min((sw - crop_w) & ~1, x_src))
    return x_src, y_top, crop_w, crop_h


def _measure_fixed_roi_motion(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    box: tuple[int, int, int, int],
) -> float:
    """Compute mean absolute grayscale pixel diff inside the exact same (x, y, bw, bh) ROI
    across two adjacent frames of the same scene. Immune to 1-2px face detector bbox wobble
    so static photos and YouTube thumbnails consistently measure ~0.0 motion.
    """
    if frame_a.shape != frame_b.shape:
        return 0.0
    x, y, bw, bh = box
    fh, fw, _ = frame_a.shape
    x0 = max(0, min(fw - 1, int(x)))
    y0 = max(0, min(fh - 1, int(y)))
    x1 = max(x0 + 1, min(fw, int(x + bw)))
    y1 = max(y0 + 1, min(fh, int(y + bh)))
    ca = frame_a[y0:y1, x0:x1].astype(np.float32)
    cb = frame_b[y0:y1, x0:x1].astype(np.float32)
    if ca.size == 0:
        return 0.0
    ga = 0.299 * ca[:, :, 0] + 0.587 * ca[:, :, 1] + 0.114 * ca[:, :, 2]
    gb = 0.299 * cb[:, :, 0] + 0.587 * cb[:, :, 1] + 0.114 * cb[:, :, 2]
    return float(np.mean(np.abs(ga - gb)))


def _robust_active_motion(motions: list[float]) -> float:
    """Summarize within-scene ROI motion energy so:
    - Static photos / thumbnails (all ~0, or a single 1-frame glitch) stay below threshold.
    - A live streamer who talks for part of a scene and listens quietly for the rest stays recognized.
    """
    if not motions:
        return 0.0
    if len(motions) <= 3:
        return float(np.mean(motions))
    ordered = sorted((float(m) for m in motions), reverse=True)
    top_k = max(2, int(math.ceil(len(ordered) * 0.35)))
    return float(np.mean(ordered[:top_k]))


def scan_hybrid_observations(
    frames_rgb: list[np.ndarray],
    sample_fps: float,
    face_detector: Callable[[np.ndarray], list[tuple[int, int, int, int]]],
) -> list[FrameFaceObservation]:
    """Pass 1: Scan frames from t=0.0 to end, marking hard scene cuts and collecting
    studio speaker candidates, corner facecam candidates, and same-scene ROI motion energy.
    """
    n_frames = len(frames_rgb)
    if n_frames == 0:
        return []

    eff_fps = max(0.5, float(sample_fps))
    is_cut = [False] * n_frames
    for i in range(1, n_frames):
        if _is_scene_cut(frames_rgb[i - 1], frames_rgb[i]):
            is_cut[i] = True

    observations: list[FrameFaceObservation] = []
    for i, fr in enumerate(frames_rgb):
        check_cancelled("smart_reframe")
        fh, fw, _ = fr.shape
        boxes = face_detector(fr)

        best_studio: tuple[float, float, float] | None = None
        corner_boxes: dict[str, tuple[float, float, float, float]] = {}
        corner_motion: dict[str, float] = {}

        # Pick adjacent same-scene reference frame for fixed-coordinate ROI motion
        ref_frame: np.ndarray | None = None
        if i > 0 and not is_cut[i]:
            ref_frame = frames_rgb[i - 1]
        elif (i + 1) < n_frames and not is_cut[i + 1]:
            ref_frame = frames_rgb[i + 1]

        for box in boxes:
            x, y, bw, bh = box
            xn = x / float(max(1, fw))
            yn = y / float(max(1, fh))
            wn = bw / float(max(1, fw))
            hn = bh / float(max(1, fh))
            cx = xn + wn / 2.0
            cy = yn + hn / 2.0

            if hn >= 0.22 and 0.25 <= cx <= 0.75:
                if best_studio is None or hn > best_studio[2]:
                    best_studio = (cx, cy, hn)

            corner = _classify_corner(cx, cy, wn, hn)
            if corner is not None and corner not in corner_boxes:
                corner_boxes[corner] = (xn, yn, wn, hn)
                if ref_frame is not None:
                    corner_motion[corner] = _measure_fixed_roi_motion(fr, ref_frame, box)

        observations.append(
            FrameFaceObservation(
                frame_idx=i,
                time_sec=round(i / eff_fps, 4),
                is_scene_cut=is_cut[i],
                studio_face=best_studio,
                corner_boxes=corner_boxes,
                corner_roi_motion=corner_motion,
            )
        )
    return observations


def _partition_observation_scenes(
    observations: list[FrameFaceObservation],
) -> list[tuple[int, int]]:
    """Split observation indices into [start_idx, end_idx) intervals at hard scene cuts."""
    if not observations:
        return []
    ranges: list[tuple[int, int]] = []
    seg_start = 0
    for i in range(1, len(observations)):
        if observations[i].is_scene_cut:
            ranges.append((seg_start, i))
            seg_start = i
    ranges.append((seg_start, len(observations)))
    return ranges


def resolve_corner_anchor(
    observations: list[FrameFaceObservation],
    src_width: int,
    src_height: int,
    sample_fps: float = 3.0,
    min_corner_consistency: float = 0.45,
    min_facecam_motion: float = 1.2,
) -> CornerAnchor | None:
    """Discover and lock the clip-wide dominant live CornerAnchor (if any).
    Rejects static B-roll / thumbnail faces (motion < min_facecam_motion) and drifting B-roll faces.
    """
    if not observations or src_width <= src_height:
        return None

    eff_fps = max(0.5, float(sample_fps))
    dt = 1.0 / eff_fps
    eff_consistency = min(float(min_corner_consistency), 0.35)
    min_abs_hits = max(2, int(round(eff_fps * 0.9)))
    scene_ranges = _partition_observation_scenes(observations)

    verified_boxes: dict[str, list[tuple[float, float, float, float]]] = {
        "top_left": [],
        "top_right": [],
        "bottom_left": [],
        "bottom_right": [],
    }
    verified_dur: dict[str, float] = {
        "top_left": 0.0,
        "top_right": 0.0,
        "bottom_left": 0.0,
        "bottom_right": 0.0,
    }

    for s_i, e_i in scene_ranges:
        seg_len = max(1, e_i - s_i)
        for corner in verified_boxes:
            hits = [
                observations[k].corner_boxes[corner]
                for k in range(s_i, e_i)
                if corner in observations[k].corner_boxes
            ]
            if len(hits) < 2:
                continue

            cov = len(hits) / float(seg_len)
            if cov < eff_consistency and len(hits) < min_abs_hits:
                continue

            # Spatial stability check: fixed webcam overlays stay near a consistent corner spot
            arr = np.array(hits, dtype=np.float32)
            cxs = arr[:, 0] + arr[:, 2] * 0.5
            cys = arr[:, 1] + arr[:, 3] * 0.5
            med_cx = float(np.median(cxs))
            med_cy = float(np.median(cys))
            mad_dist = float(np.median(np.hypot(cxs - med_cx, cys - med_cy)))
            if mad_dist > 0.085:
                continue

            motions = [
                observations[k].corner_roi_motion[corner]
                for k in range(s_i, e_i)
                if corner in observations[k].corner_roi_motion
            ]
            active_motion = _robust_active_motion(motions)
            if float(min_facecam_motion) > 0.0 and active_motion < float(min_facecam_motion):
                continue

            inliers = [
                h
                for h in hits
                if math.hypot((h[0] + h[2] * 0.5) - med_cx, (h[1] + h[3] * 0.5) - med_cy) <= 0.12
            ]
            if len(inliers) >= 2:
                verified_boxes[corner].extend(inliers)
                verified_dur[corner] += seg_len * dt

    best_corner = max(
        verified_dur.keys(),
        key=lambda c: (verified_dur[c], len(verified_boxes[c])),
    )
    if verified_dur[best_corner] <= 0.0 or not verified_boxes[best_corner]:
        return None

    med_x, med_y, med_w, med_h = (
        float(v) for v in np.median(np.array(verified_boxes[best_corner], dtype=np.float32), axis=0)
    )
    cam_box = _build_cam_box(
        med_x, med_y, med_w, med_h, src_width, src_height, target_aspect=1.25
    )
    min_cx, max_cx = _crop_center_bounds(src_width, src_height)
    main_cx = round(
        _clamp_cx(0.56 if best_corner.endswith("_left") else 0.44, min_cx, max_cx),
        4,
    )
    return CornerAnchor(
        corner=best_corner,
        face_box_norm=(med_x, med_y, med_w, med_h),
        cam_box=cam_box,
        main_crop_x=main_cx,
        confirmed_duration_sec=round(verified_dur[best_corner], 3),
    )


def _matches_corner_anchor(
    box_norm: tuple[float, float, float, float],
    anchor: CornerAnchor,
) -> bool:
    """Verify a detected corner box belongs to the locked CornerAnchor (not an unrelated thumbnail)."""
    xn, yn, wn, hn = box_norm
    ax, ay, aw, ah = anchor.face_box_norm
    cx, cy = xn + wn * 0.5, yn + hn * 0.5
    acx, acy = ax + aw * 0.5, ay + ah * 0.5
    return abs(cx - acx) <= 0.12 and abs(cy - acy) <= 0.14


def build_hybrid_split_timeline(
    observations: list[FrameFaceObservation],
    src_width: int,
    src_height: int,
    clip_duration: float,
    sample_fps: float = 3.0,
    anchor: CornerAnchor | None = None,
    min_facecam_motion: float = 1.2,
    hysteresis_sec: float = 4.5,
    lookahead_start_sec: float = 3.0,
    min_segment_sec: float = 1.35,
    frames_rgb: list[np.ndarray] | None = None,
) -> list[ReframeShot]:
    """Pass 2: Pure two-pass look-ahead mode classifier with:
    1. Corner Anchor lock & hysteresis hold (3.5-5.0s dropout survival when streamer turns head).
    2. Post-cut static B-roll / thumbnail rejection (zero/low motion or non-anchor faces rejected).
    3. Scene-cut-aligned look-ahead (back-fills t=0.0 and post-cut delayed face detections to exact
       first frame of the scene so 1-2s letterbox flashes never occur).
    4. Intra-scene and flash-sandwich flicker suppression (< min_segment_sec).
    """
    dur = round(max(0.1, float(clip_duration)), 3)
    full_box = (0, 0, max(2, int(src_width) & ~1), max(2, int(src_height) & ~1))
    if not observations or src_width <= src_height:
        return [ReframeShot(0.0, dur, 0.5, "studio_full")]

    eff_fps = max(0.5, float(sample_fps))
    dt = 1.0 / eff_fps
    n_obs = len(observations)
    min_cx, max_cx = _crop_center_bounds(src_width, src_height)
    scene_ranges = _partition_observation_scenes(observations)

    # Frame-level mode & metadata buffers across [0..n_obs)
    frame_modes: list[str] = ["screen_fit"] * n_obs

    for s_i, e_i in scene_ranges:
        seg_len = e_i - s_i
        if seg_len <= 0:
            continue

        # Scene-level liveness gate for CornerAnchor after a hard scene cut:
        # Reject static screenshot / thumbnail faces that happen to overlap the anchor corner.
        anchor_valid_in_scene = False
        if anchor is not None:
            anchor_idxs = [
                k
                for k in range(s_i, e_i)
                if anchor.corner in observations[k].corner_boxes
                and _matches_corner_anchor(observations[k].corner_boxes[anchor.corner], anchor)
            ]
            if len(anchor_idxs) >= 2 or (seg_len == 1 and len(anchor_idxs) == 1):
                motions = [
                    observations[k].corner_roi_motion[anchor.corner]
                    for k in anchor_idxs
                    if anchor.corner in observations[k].corner_roi_motion
                ]
                active_motion = _robust_active_motion(motions)
                if float(min_facecam_motion) <= 0.0 or active_motion >= (float(min_facecam_motion) * 0.65):
                    anchor_valid_in_scene = True

        # Per-frame raw evidence inside this scene: "split_facecam" | "studio_full" | None
        raw_ev: list[str | None] = [None] * seg_len
        studio_hits_count = sum(
            1 for k in range(s_i, e_i) if observations[k].studio_face is not None
        )
        studio_scene_ok = studio_hits_count >= 2 or (
            seg_len <= 2 and studio_hits_count >= 1
        )

        for local_i, k in enumerate(range(s_i, e_i)):
            obs = observations[k]
            has_anchor = (
                anchor_valid_in_scene
                and anchor is not None
                and anchor.corner in obs.corner_boxes
                and _matches_corner_anchor(obs.corner_boxes[anchor.corner], anchor)
            )
            has_studio = studio_scene_ok and (obs.studio_face is not None)
            if has_anchor and not has_studio:
                raw_ev[local_i] = "split_facecam"
            elif has_studio and not has_anchor:
                raw_ev[local_i] = "studio_full"
            elif has_anchor and has_studio:
                # Large centered speaker takes priority only if studio dominates the scene
                raw_ev[local_i] = (
                    "studio_full"
                    if studio_hits_count > len(
                        [1 for x in range(s_i, e_i) if anchor.corner in observations[x].corner_boxes]
                    )
                    else "split_facecam"
                )

        # Look-ahead start alignment: if first face evidence appears within lookahead_start_sec
        # after t=0.0 or after a hard scene cut (with no competing evidence before it),
        # snap the mode cleanly to the very first frame of the scene (local_i = 0).
        first_ev_idx = next((idx for idx, ev in enumerate(raw_ev) if ev is not None), None)
        scene_modes: list[str] = ["screen_fit"] * seg_len

        if first_ev_idx is not None:
            first_mode = raw_ev[first_ev_idx]
            assert first_mode is not None
            lead_gap_sec = first_ev_idx * dt
            # Also align to scene start if the entire scene has only one active mode and >= 35% coverage
            active_same = sum(1 for ev in raw_ev if ev == first_mode)
            has_other_mode = any(ev is not None and ev != first_mode for ev in raw_ev)
            if lead_gap_sec <= float(lookahead_start_sec) or (
                not has_other_mode and (active_same / float(seg_len)) >= 0.35
            ):
                start_fill = 0
            else:
                start_fill = first_ev_idx

            active_mode: str | None = None
            last_confirmed_t = -1e9

            for local_i in range(seg_len):
                t_rel = local_i * dt
                ev = raw_ev[local_i]
                if local_i < start_fill:
                    scene_modes[local_i] = "screen_fit"
                    continue
                if local_i == start_fill and ev is None:
                    active_mode = first_mode
                    # Anchor confirmation time to first real detection so lead backfill doesn't eat hysteresis
                    last_confirmed_t = first_ev_idx * dt
                    scene_modes[local_i] = active_mode
                    continue

                if ev is not None:
                    active_mode = ev
                    last_confirmed_t = t_rel
                    scene_modes[local_i] = active_mode
                elif active_mode is not None:
                    # Hysteresis hold + same-scene bridge look-ahead
                    elapsed_miss = t_rel - last_confirmed_t
                    next_same = next(
                        (
                            j
                            for j in range(local_i + 1, seg_len)
                            if raw_ev[j] == active_mode
                        ),
                        None,
                    )
                    bridge_ok = (
                        next_same is not None
                        and ((next_same * dt) - last_confirmed_t) <= max(float(hysteresis_sec), 5.0)
                    )
                    if elapsed_miss <= float(hysteresis_sec) or bridge_ok:
                        scene_modes[local_i] = active_mode
                    else:
                        active_mode = None
                        scene_modes[local_i] = "screen_fit"
                else:
                    scene_modes[local_i] = "screen_fit"

            # Intra-scene flicker suppression: merge sub-runs shorter than min_segment_sec
            min_run_frames = max(2, int(round(float(min_segment_sec) * eff_fps)))
            scene_modes = _suppress_intra_scene_flicker(scene_modes, min_run_frames)

        for local_i, k in enumerate(range(s_i, e_i)):
            frame_modes[k] = scene_modes[local_i]

    # Cross-cut transient flash / fade-in suppression:
    # 1) Leading < 1.0s screen_fit fade-in at t=0.0 before a solid (>= 2.0s) face shot
    # 2) < 1.2s screen_fit flash sandwiched between two identical active face modes
    frame_modes = _suppress_cross_cut_flash_flicker(frame_modes, eff_fps)

    # Convert frame_modes + hard scene boundaries into contiguous ReframeShot segments
    runs: list[tuple[int, int, str]] = []
    run_s = 0
    for i in range(1, n_obs):
        mode_changed = frame_modes[i] != frame_modes[run_s]
        # Keep hard scene cut boundary for studio_full (in case speaker shifted x) or split_facecam ROI
        cut_boundary = observations[i].is_scene_cut and frame_modes[i] in ("studio_full", "split_facecam")
        if mode_changed or cut_boundary:
            runs.append((run_s, i, frame_modes[run_s]))
            run_s = i
    runs.append((run_s, n_obs, frame_modes[run_s]))

    shots: list[ReframeShot] = []
    for r_s, r_e, mode in runs:
        t0 = 0.0 if r_s == 0 else round(r_s / eff_fps, 3)
        t1 = dur if r_e >= n_obs else round(min(dur, r_e / eff_fps), 3)
        if t1 <= t0:
            continue

        if mode == "split_facecam" and anchor is not None:
            seg_slice = frames_rgb[r_s:r_e] if frames_rgb is not None else []
            trim_n = max(1, int(round(eff_fps * 0.25)))
            roi_frames = (
                seg_slice[trim_n : len(seg_slice) - trim_n]
                if len(seg_slice) > (2 * trim_n + 2)
                else seg_slice
            )
            content_box = compute_content_roi(
                roi_frames, src_width, src_height, cam_box=anchor.cam_box
            )
            shot = ReframeShot(
                start_sec=t0,
                end_sec=t1,
                crop_x=anchor.main_crop_x,
                layout_type="split_facecam",
                cam_box=anchor.cam_box,
                corner=anchor.corner,
                face_low=True,
                content_box=content_box,
            )
        elif mode == "studio_full":
            st_hits = [
                observations[k].studio_face
                for k in range(r_s, r_e)
                if observations[k].studio_face is not None
            ]
            if st_hits:
                med_cx = float(np.median([h[0] for h in st_hits if h is not None]))
                med_cy = float(np.median([h[1] for h in st_hits if h is not None]))
            else:
                med_cx, med_cy = 0.5, 0.45
            shot = ReframeShot(
                start_sec=t0,
                end_sec=t1,
                crop_x=round(_clamp_cx(med_cx, min_cx, max_cx), 4),
                layout_type="studio_full",
                face_low=(med_cy >= 0.55),
            )
        else:
            shot = ReframeShot(
                start_sec=t0,
                end_sec=t1,
                crop_x=0.5,
                layout_type="screen_fit",
                content_box=full_box,
            )

        if (
            shots
            and shots[-1].layout_type == shot.layout_type
            and shots[-1].cam_box == shot.cam_box
            and _content_boxes_close(shots[-1].content_box, shot.content_box)
            and abs(shots[-1].crop_x - shot.crop_x) < 0.04
        ):
            prev = shots[-1]
            shots[-1] = ReframeShot(
                start_sec=prev.start_sec,
                end_sec=shot.end_sec,
                crop_x=prev.crop_x,
                layout_type=prev.layout_type,
                cam_box=prev.cam_box,
                corner=prev.corner,
                face_low=(prev.face_low or shot.face_low),
                content_box=prev.content_box,
            )
        else:
            shots.append(shot)

    return shots if shots else [ReframeShot(0.0, dur, 0.5, "screen_fit", content_box=full_box)]


def _content_boxes_close(
    a: tuple[int, int, int, int] | None,
    b: tuple[int, int, int, int] | None,
    tol_px: int = 24,
) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return all(abs(int(va) - int(vb)) <= tol_px for va, vb in zip(a, b))


def _suppress_intra_scene_flicker(modes: list[str], min_run_frames: int) -> list[str]:
    """Absorb short (< min_run_frames) mode flickers inside a single continuous scene."""
    if len(modes) <= 1 or min_run_frames <= 1:
        return list(modes)

    out = list(modes)
    for _ in range(6):
        runs: list[list[int | str]] = []
        s = 0
        for i in range(1, len(out)):
            if out[i] != out[s]:
                runs.append([s, i, out[s]])
                s = i
        runs.append([s, len(out), out[s]])
        if len(runs) <= 1:
            break

        changed = False
        for r_idx, (rs, re, rmode) in enumerate(runs):
            r_len = int(re) - int(rs)
            if r_len >= min_run_frames:
                continue
            prev_r = runs[r_idx - 1] if r_idx > 0 else None
            next_r = runs[r_idx + 1] if (r_idx + 1) < len(runs) else None
            if prev_r is not None and next_r is not None:
                if prev_r[2] == next_r[2]:
                    replacement = str(prev_r[2])
                else:
                    prev_len = int(prev_r[1]) - int(prev_r[0])
                    next_len = int(next_r[1]) - int(next_r[0])
                    replacement = str(prev_r[2]) if prev_len >= next_len else str(next_r[2])
            elif prev_r is not None:
                replacement = str(prev_r[2])
            elif next_r is not None:
                replacement = str(next_r[2])
            else:
                continue

            if replacement != rmode:
                for k in range(int(rs), int(re)):
                    out[k] = replacement
                changed = True
                break
        if not changed:
            break
    return out


def _suppress_cross_cut_flash_flicker(modes: list[str], sample_fps: float) -> list[str]:
    """Eliminate sub-second fade-in letterbox flashes at 00:00 and < 1.2s flashbang sandwiches."""
    if len(modes) <= 1:
        return list(modes)

    out = list(modes)
    lead_max = max(1, int(round(sample_fps * 1.0)))
    solid_min = max(2, int(round(sample_fps * 1.8)))
    sandwich_max = max(1, int(round(sample_fps * 1.2)))

    def _to_runs(seq: list[str]) -> list[tuple[int, int, str]]:
        res: list[tuple[int, int, str]] = []
        s = 0
        for i in range(1, len(seq)):
            if seq[i] != seq[s]:
                res.append((s, i, seq[s]))
                s = i
        res.append((s, len(seq), seq[s]))
        return res

    runs = _to_runs(out)
    # 1) Leading < 1.0s fade-in screen_fit before a solid active face shot
    if (
        len(runs) >= 2
        and runs[0][2] == "screen_fit"
        and (runs[0][1] - runs[0][0]) <= lead_max
        and runs[1][2] in ("split_facecam", "studio_full")
        and (runs[1][1] - runs[1][0]) >= solid_min
    ):
        for k in range(runs[0][0], runs[0][1]):
            out[k] = runs[1][2]

    # 2) < 1.2s screen_fit flash sandwiched between two identical active face modes
    runs = _to_runs(out)
    for idx in range(1, len(runs) - 1):
        rs, re, rmode = runs[idx]
        prev_mode = runs[idx - 1][2]
        next_mode = runs[idx + 1][2]
        if (
            rmode == "screen_fit"
            and (re - rs) <= sandwich_max
            and prev_mode == next_mode
            and prev_mode in ("split_facecam", "studio_full")
        ):
            for k in range(rs, re):
                out[k] = prev_mode
    return out


def analyze_frames_for_hybrid_split(
    frames_rgb: list[np.ndarray],
    src_width: int,
    src_height: int,
    clip_duration: float,
    sample_fps: float = 3.0,
    min_corner_consistency: float = 0.45,
    min_facecam_motion: float = 1.2,
    hysteresis_sec: float = 4.5,
    lookahead_start_sec: float = 3.0,
    min_segment_sec: float = 1.35,
    face_detector: Callable[[np.ndarray], list[tuple[int, int, int, int]]] | None = None,
) -> list[ReframeShot]:
    """Two-pass scene-aligned hybrid layout engine for 16:9 -> 9:16 Shorts:
    - Type A (studio_full):   Large centered speaker -> 9:16 full-screen crop
    - Type B (split_facecam): Live locked CornerAnchor + Content-ROI auto-zoom + hysteresis
    - Type C (screen_fit):    Faceless screen / B-roll / static poster faces -> 16:9 blurred fit
    """
    dur = round(max(0.1, float(clip_duration)), 3)
    full_box = (0, 0, max(2, int(src_width) & ~1), max(2, int(src_height) & ~1))
    if not frames_rgb or src_width <= src_height:
        return [ReframeShot(0.0, dur, 0.5, "studio_full")]

    detector = face_detector if face_detector is not None else _build_default_face_detector()
    if detector is None:
        return [ReframeShot(0.0, dur, 0.5, "screen_fit", content_box=full_box)]

    observations = scan_hybrid_observations(
        frames_rgb=frames_rgb,
        sample_fps=sample_fps,
        face_detector=detector,
    )
    anchor = resolve_corner_anchor(
        observations=observations,
        src_width=src_width,
        src_height=src_height,
        sample_fps=sample_fps,
        min_corner_consistency=min_corner_consistency,
        min_facecam_motion=min_facecam_motion,
    )
    return build_hybrid_split_timeline(
        observations=observations,
        src_width=src_width,
        src_height=src_height,
        clip_duration=dur,
        sample_fps=sample_fps,
        anchor=anchor,
        min_facecam_motion=min_facecam_motion,
        hysteresis_sec=hysteresis_sec,
        lookahead_start_sec=lookahead_start_sec,
        min_segment_sec=min_segment_sec,
        frames_rgb=frames_rgb,
    )


def compute_hybrid_split_shots(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    src_width: int,
    src_height: int,
    sample_fps: float = 3.0,
    min_corner_consistency: float = 0.45,
    min_facecam_motion: float = 1.2,
    hysteresis_sec: float = 4.5,
) -> list[ReframeShot]:
    """Decode ONLY [start_sec, end_sec] at 3 FPS on CPU and build hybrid split shots."""
    dur = round(max(0.1, float(end_sec) - float(start_sec)), 3)
    full_box = (0, 0, max(2, int(src_width) & ~1), max(2, int(src_height) & ~1))
    if src_width <= src_height or dur <= 0.1 or not video_path.is_file():
        return [ReframeShot(0.0, dur, 0.5, "studio_full")]

    if _build_default_face_detector() is None:
        logger.warning("split_facecam unavailable (no OpenCV detector); falling back to screen_fit.")
        return [ReframeShot(0.0, dur, 0.5, "screen_fit", content_box=full_box)]

    frames = _decode_clip_frames(video_path, start_sec, end_sec, src_width, src_height, sample_fps)
    if not frames:
        return [ReframeShot(0.0, dur, 0.5, "screen_fit", content_box=full_box)]

    return analyze_frames_for_hybrid_split(
        frames_rgb=frames,
        src_width=src_width,
        src_height=src_height,
        clip_duration=dur,
        sample_fps=sample_fps,
        min_corner_consistency=min_corner_consistency,
        min_facecam_motion=min_facecam_motion,
        hysteresis_sec=hysteresis_sec,
    )
