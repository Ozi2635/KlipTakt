"""Action / Kill Montage Shorts generator with pluggable GameDetector profiles.
Default profile ('generic') is game-agnostic (audio action peaks + mic reactions +
visual motion/luminance dynamics with static menu/pause screen rejection).
Optional profile ('war_thunder') adds War Thunder temporal-delta kill-banner HUD
verification, death-card rejection, plane/tank consistency, and multi-kill merging.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import threading
from typing import Any, Callable, Protocol

import numpy as np

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.cancellation import (
    OperationCancelled,
    check_cancelled,
    get_active_controller,
    wait_proc_cancellable,
)
from core.transcriber import TranscriptResult, WordTimestamp, format_hh_mm_ss

_MONTAGE_TEMPLATES: dict[str, dict[str, str]] = {
    "tr": {
        "title": "Aksiyon Montajı #{idx} ({kills} vuruş)",
        "title_no_kill": "Aksiyon Montajı #{idx} ({hits} an)",
        "tags": "#shorts #montaj #aksiyon",
        "reason_kills": "{window} aralığından {hits} klip ({kills} görsel vuruş onayı, araç: {vehicle}).",
        "reason_generic": "{window} aralığından {hits} öne çıkan aksiyon klibi.",
    },
    "en": {
        "title": "Action Montage #{idx} ({kills} kills)",
        "title_no_kill": "Action Montage #{idx} ({hits} hits)",
        "tags": "#shorts #montage #highlights",
        "reason_kills": "{hits} clips from {window} ({kills} visual kill confirmations, vehicle: {vehicle}).",
        "reason_generic": "{hits} action highlight clips from {window}.",
    },
    "de": {
        "title": "Action-Montage #{idx} ({kills} Abschüsse)",
        "title_no_kill": "Action-Montage #{idx} ({hits} Szenen)",
        "tags": "#shorts #montage #highlights",
        "reason_kills": "{hits} Clips aus {window} ({kills} visuelle Abschuss-Bestätigungen, Fahrzeug: {vehicle}).",
        "reason_generic": "{hits} Action-Highlight-Clips aus {window}.",
    },
    "ru": {
        "title": "Экшен-монтаж #{idx} ({kills} фрагов)",
        "title_no_kill": "Экшен-монтаж #{idx} ({hits} моментов)",
        "tags": "#shorts #монтаж #хайлайты",
        "reason_kills": "{hits} клипов из {window} ({kills} подтверждённых фрагов, техника: {vehicle}).",
        "reason_generic": "{hits} лучших экшен-клипов из {window}.",
    },
    "zh": {
        "title": "高燃混剪 #{idx}（{kills} 次击杀）",
        "title_no_kill": "高燃混剪 #{idx}（{hits} 个瞬间）",
        "tags": "#shorts #混剪 #高能时刻",
        "reason_kills": "来自 {window} 的 {hits} 个片段（{kills} 次视觉击杀确认，载具：{vehicle}）。",
        "reason_generic": "来自 {window} 的 {hits} 个高能片段。",
    },
}


@dataclass
class MontageHit:
    start_sec: float
    end_sec: float
    peak_sec: float
    score: float
    visual_confirmed: bool
    label: str
    reason: str
    vehicle_type: str = "unknown"  # "plane" | "tank" | "unknown"
    kill_count: int = 0

    @property
    def duration_sec(self) -> float:
        return round(self.end_sec - self.start_sec, 3)


@dataclass
class MontageSequence:
    hits: list[MontageHit]
    total_duration_sec: float
    window_start_sec: float
    window_end_sec: float
    title: str
    description: str
    reason: str
    vehicle_type: str = "unknown"


def _red_banner_stats(roi: np.ndarray) -> tuple[float, int, float]:
    """Return (red_ratio, active_rows, horizontal_span_ratio) for War Thunder salmon-red text."""
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)
    mask = (r >= 168) & ((r - g) >= 52) & ((r - b) >= 52) & (np.abs(g - b) <= 68)
    ratio = float(np.mean(mask))
    if ratio <= 0.0:
        return 0.0, 0, 0.0
    row_counts = np.sum(mask, axis=1)
    min_px = max(3, int(roi.shape[1] * 0.035))
    hit_rows = int(np.sum(row_counts >= min_px))
    col_hits = np.where(np.any(mask, axis=0))[0]
    span = float(col_hits[-1] - col_hits[0] + 1) / max(1.0, float(roi.shape[1])) if len(col_hits) else 0.0
    return ratio, hit_rows, span


def _is_death_screen(frame: np.ndarray) -> bool:
    """Detect War Thunder death summary overlay cards (dark low-saturation top & bottom panels)."""
    h, w, _ = frame.shape
    top_p = frame[int(h * 0.04) : int(h * 0.27), int(w * 0.30) : int(w * 0.70)]
    bot_p = frame[int(h * 0.66) : int(h * 0.94), int(w * 0.30) : int(w * 0.70)]
    top_mx = top_p.max(axis=2)
    top_mn = top_p.min(axis=2)
    bot_mx = bot_p.max(axis=2)
    bot_mn = bot_p.min(axis=2)
    top_dark = float(np.mean((top_mx < 80) & ((top_mx - top_mn) < 32)))
    bot_dark = float(np.mean((bot_mx < 80) & ((bot_mx - bot_mn) < 32)))
    return top_dark > 0.45 and bot_dark > 0.35


def classify_vehicle_from_frame(frame: np.ndarray) -> str:
    """Classify War Thunder gameplay frame as 'tank' or 'plane' using HUD signatures.
    - Tanks display a circular slate-blue status diagram at bottom-left (x: 1..17%, y: 68..96%)
      plus a centered dark-bordered ammo/repair hotbar at bottom-center (x: 38..62%, y: 88..98%).
    - Planes in flight lack both the circular tank radar and bottom-center ammo bar.
    """
    h, w, _ = frame.shape
    if w <= h:
        return "unknown"

    # 1. Bottom-left circular tank status panel (distinct cool slate-blue circular background)
    bl = frame[int(h * 0.70) : int(h * 0.95), int(w * 0.015) : int(w * 0.165)].astype(np.int16)
    bl_r, bl_g, bl_b = bl[:, :, 0], bl[:, :, 1], bl[:, :, 2]
    slate_blue_mask = (bl_b >= bl_r + 12) & (bl_b >= 60) & (bl_b <= 155) & (bl_r <= 110)
    bl_slate_ratio = float(np.mean(slate_blue_mask))

    # 2. Bottom-center ammo/FPE hotbar contrast vs region immediately above
    hb = frame[int(h * 0.88) : int(h * 0.98), int(w * 0.38) : int(w * 0.62)].astype(np.float32)
    hb_dark = float(np.mean(hb.max(axis=2) < 68))
    hb_v_edge = float(np.mean(np.abs(np.diff(hb, axis=0))))

    if bl_slate_ratio >= 0.30 or (hb_dark >= 0.10 and hb_v_edge >= 8.0):
        return "tank"
    if bl_slate_ratio <= 0.12 and hb_dark <= 0.04:
        return "plane"
    return "unknown"


class GameDetector(Protocol):
    """Pluggable visual highlight detector interface for Action Montage."""

    profile_id: str
    extra_tags: str
    group_by_vehicle: bool

    def inspect_candidate(
        self,
        video_path: Path,
        center_sec: float,
        video_width: int,
        video_height: int,
        window_before: float = 4.0,
        window_after: float = 4.0,
    ) -> tuple[float | None, str]:
        ...


def _decode_candidate_rgb_frames(
    video_path: Path,
    center_sec: float,
    video_width: int,
    video_height: int,
    window_before: float = 4.0,
    window_after: float = 4.0,
    fps_sample: int = 2,
) -> tuple[float, list[np.ndarray], int, int]:
    """Decode a compact RGB24 frame window via FFmpeg pipe with cooperative cancellation."""
    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    start_t = max(0.0, center_sec - window_before)
    dur_t = max(1.0, window_before + window_after)

    if video_width >= video_height:
        out_w, out_h = 320, 180
    else:
        out_w, out_h = 180, 320

    frame_size = out_w * out_h * 3
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-ss",
        f"{start_t:.3f}",
        "-i",
        str(video_path.resolve()),
        "-t",
        f"{dur_t:.3f}",
        "-vf",
        f"scale={out_w}:{out_h},fps={fps_sample}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    ctrl = get_active_controller()
    check_cancelled("shorts_montage", ctrl)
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
            timeout_sec=60,
            stage="shorts_montage",
            controller=ctrl,
        )
    except OperationCancelled:
        reader.join(timeout=1.0)
        raise
    except subprocess.TimeoutExpired:
        reader.join(timeout=1.0)
        return start_t, [], out_w, out_h
    finally:
        if ctrl is not None:
            ctrl.unregister_proc(proc)
    reader.join(timeout=2.0)

    raw = b"".join(chunks)
    if ret != 0 or len(raw) < frame_size:
        return start_t, [], out_w, out_h

    n_frames = len(raw) // frame_size
    frames = [
        np.frombuffer(raw[i * frame_size : (i + 1) * frame_size], dtype=np.uint8).reshape(
            (out_h, out_w, 3)
        )
        for i in range(n_frames)
    ]
    return start_t, frames, out_w, out_h


_SPONSOR_STRONG_PHRASES = (
    "sponsor",
    "sponsored",
    "promo code",
    "code activated",
    "fast cash",
    "instant sale",
    "use code",
    "link in description",
    "link in the description",
    "affiliate",
    "indirim kodu",
    "promosyon kodu",
    "kupon kodu",
    "abone ol",
    "pirateswap",
    "skinport",
    "csfloat",
    "dmarket",
    "skinsmonkey",
    "tradeit",
    "hellcase",
    "keydrop",
    "cs.money",
    "csmoney",
    "bitskins",
    "referans kodu",
    "açıklamadaki link",
    "aciklamadaki link",
)

_COMMERCIAL_KEYWORDS = {
    "deposit",
    "bonus",
    "coupon",
    "kupon",
    "discount",
    "indirim",
    "cashback",
    "giveaway",
    "çekiliş",
    "cekilis",
    "promo",
    "referral",
    "skins",
    "withdraw",
    "signup",
    "register",
    "offer",
    "deal",
    "komisyon",
    "sponsorlu",
}


def _normalize_tr_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "i").lower()


def _is_sponsor_window(
    transcript: TranscriptResult | None,
    start_sec: float,
    end_sec: float,
    pad_sec: float = 4.0,
) -> bool:
    """Return True if the transcript overlapping [start_sec - pad, end_sec + pad] looks like a sponsor/ad read."""
    if transcript is None or not transcript.segments:
        return False
    lo = start_sec - pad_sec
    hi = end_sec + pad_sec
    parts: list[str] = []
    for seg in transcript.segments:
        if seg.end < lo or seg.start > hi:
            continue
        if seg.words:
            for w in seg.words:
                if w.end >= lo and w.start <= hi:
                    parts.append(w.word)
        elif seg.text.strip():
            parts.append(seg.text)
    if not parts:
        return False
    norm = _normalize_tr_lower(" ".join(parts))
    if any(phrase in norm for phrase in _SPONSOR_STRONG_PHRASES):
        return True
    tokens = set(re.findall(r"[a-zçğıöşü0-9]+", norm))
    return len(tokens & _COMMERCIAL_KEYWORDS) >= 2


def _frame_luma(frame: np.ndarray) -> np.ndarray:
    return (
        0.299 * frame[:, :, 0].astype(np.float32)
        + 0.587 * frame[:, :, 1].astype(np.float32)
        + 0.114 * frame[:, :, 2].astype(np.float32)
    )


def _is_flashbang_frame(frame: np.ndarray) -> bool:
    """Detect blinding white flashbang frames (>= 60% pixels with luma > 235)."""
    return float(np.mean(_frame_luma(frame) > 235.0)) >= 0.60


def _is_dark_menu_overlay_frame(frame: np.ndarray) -> bool:
    """Detect dark translucent overlays (TAB scoreboard, buy menu, pause menu)."""
    h, w, _ = frame.shape
    region = frame[int(h * 0.12) : int(h * 0.88), int(w * 0.15) : int(w * 0.85)]
    if region.size == 0:
        return False
    mx = region.max(axis=2)
    mn = region.min(axis=2)
    sat = mx - mn
    return float(np.mean((mx < 75) & (sat < 28))) >= 0.55


def _has_static_desktop_chrome(frames: list[np.ndarray]) -> bool:
    """Detect static browser top bar or Windows dark taskbar across sampled frames."""
    if len(frames) < 2:
        return False
    h, _, _ = frames[0].shape
    strips = (
        (0, max(2, int(h * 0.10))),
        (min(h - 2, int(h * 0.93)), h),
    )
    for y0, y1 in strips:
        diffs = [
            float(
                np.mean(
                    np.abs(
                        frames[i][y0:y1].astype(np.float32)
                        - frames[i - 1][y0:y1].astype(np.float32)
                    )
                )
            )
            for i in range(1, len(frames))
        ]
        if float(np.mean(diffs)) >= 1.2:
            continue
        mid = frames[len(frames) // 2][y0:y1]
        luma = _frame_luma(mid)
        sat = mid.max(axis=2) - mid.min(axis=2)
        low_sat = sat < 22
        bright_bar = float(np.mean(low_sat & (luma > 215.0))) >= 0.75
        dark_bar = float(np.mean(low_sat & (luma < 45.0))) >= 0.75
        if bright_bar or dark_bar:
            return True
    return False


def _is_red_death_frame(frame: np.ndarray, local_motion: float) -> bool:
    """Detect red death screens or low-motion damage vignettes."""
    h, w, _ = frame.shape
    r = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    b = frame[:, :, 2].astype(np.int16)
    red_mask = (r >= 120) & ((r - np.maximum(g, b)) >= 45)
    if float(np.mean(red_mask)) >= 0.35:
        return True
    if local_motion < 10.0:
        bh = max(1, int(h * 0.15))
        bw = max(1, int(w * 0.15))
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:bh, :] = True
        border_mask[h - bh :, :] = True
        border_mask[:, :bw] = True
        border_mask[:, w - bw :] = True
        if float(np.mean(red_mask[border_mask])) >= 0.45:
            return True
    return False


def _is_flat_smoke_or_wall_frame(frame: np.ndarray) -> bool:
    """Detect flat low-detail frames such as prolonged smoke screens or staring at a wall."""
    gray = _frame_luma(frame)
    if gray.shape[0] < 4 or gray.shape[1] < 4:
        return True
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    edge_mean = float(np.mean(np.abs(np.diff(gray, axis=1)))) + float(
        np.mean(np.abs(np.diff(gray, axis=0)))
    )
    return float(np.var(lap)) < 25.0 or edge_mean < 3.5


class GenericGameDetector:
    """Game-agnostic visual dynamics detector with median-motion scoring and
    flashbang, TAB/buy-menu, desktop chrome, red-death, and flat-smoke rejection.
    """

    profile_id: str = "generic"
    extra_tags: str = ""
    group_by_vehicle: bool = False

    def inspect_candidate(
        self,
        video_path: Path,
        center_sec: float,
        video_width: int,
        video_height: int,
        window_before: float = 4.0,
        window_after: float = 4.0,
    ) -> tuple[float | None, str]:
        if not video_path.is_file() or video_width <= 0 or video_height <= 0:
            return None, "generic"
        fps_sample = 2
        start_t, frames, _, _ = _decode_candidate_rgb_frames(
            video_path=video_path,
            center_sec=center_sec,
            video_width=video_width,
            video_height=video_height,
            window_before=window_before,
            window_after=window_after,
            fps_sample=fps_sample,
        )
        if len(frames) < 4:
            return None, "generic"

        if _has_static_desktop_chrome(frames):
            return None, "generic"

        diffs = [
            float(
                np.mean(
                    np.abs(
                        frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)
                    )
                )
            )
            for i in range(1, len(frames))
        ]
        # Median suppresses single-frame TAB/menu/browser-tab pixel spikes
        median_motion = float(np.median(diffs))
        if median_motion < 7.5:
            return None, "generic"

        bad_flags: list[bool] = []
        for i, frame in enumerate(frames):
            local_motion = diffs[i - 1] if i > 0 else diffs[0]
            is_bad = (
                _is_flashbang_frame(frame)
                or _is_dark_menu_overlay_frame(frame)
                or _is_red_death_frame(frame, local_motion)
                or _is_flat_smoke_or_wall_frame(frame)
            )
            bad_flags.append(is_bad)

        if (sum(bad_flags) / float(len(frames))) >= 0.35:
            return None, "generic"

        best_idx: int | None = None
        best_diff = -1.0
        for i in range(1, len(frames)):
            if bad_flags[i]:
                continue
            if diffs[i - 1] > best_diff:
                best_diff = diffs[i - 1]
                best_idx = i

        if best_idx is None:
            return None, "generic"
        return round(start_t + (best_idx / float(fps_sample)), 3), "generic"


class WarThunderGameDetector:
    """Optional War Thunder HUD kill-banner, death-card, and vehicle classifier profile."""

    profile_id: str = "war_thunder"
    extra_tags: str = "#warthunder"
    group_by_vehicle: bool = True

    def inspect_candidate(
        self,
        video_path: Path,
        center_sec: float,
        video_width: int,
        video_height: int,
        window_before: float = 4.0,
        window_after: float = 4.0,
    ) -> tuple[float | None, str]:
        """Scan a candidate window with a single compact 320x180 (or vertical 180x320) FFmpeg pass.
        Enforces:
          - Strict kill-banner ROI y: 12%..30% (excludes top 0%..11% 'Savaşa!' / score bar)
          - Temporal delta: red banner at t must NOT already be present at t - 2.0s
          - Static screen rejection (hangar / tech tree / tactical map)
          - Death screen card rejection
          - Vehicle classification ('plane' | 'tank' | 'unknown')
        Returns (kill_timestamp_sec | None, vehicle_type).
        """
        if not video_path.is_file() or video_width <= 0 or video_height <= 0:
            return None, "unknown"

        fps_sample = 2
        start_t, frames, out_w, out_h = _decode_candidate_rgb_frames(
            video_path=video_path,
            center_sec=center_sec,
            video_width=video_width,
            video_height=video_height,
            window_before=window_before,
            window_after=window_after,
            fps_sample=fps_sample,
        )
        if not frames:
            return None, "unknown"

        if video_width >= video_height:
            x0, x1 = int(out_w * 0.33), int(out_w * 0.67)
        else:
            x0, x1 = int(out_w * 0.12), int(out_w * 0.88)
        y0, y1 = int(out_h * 0.12), int(out_h * 0.30)

        n_frames = len(frames)
        mid_vehicle = classify_vehicle_from_frame(frames[n_frames // 2])
        if n_frames < 5:
            return None, mid_vehicle

        roi_stats = [_red_banner_stats(f[y0:y1, x0:x1]) for f in frames]
        roi_h = max(1, y1 - y0)

        for i in range(4, n_frames):
            cur_ratio, cur_rows, cur_span = roi_stats[i]
            prev_ratio, _, _ = roi_stats[i - 4]  # exactly 2.0s earlier at fps=2

            # 1. Banner presence (rejects tiny noise & small single-word 'Asist' when span is tiny)
            if not (0.0045 <= cur_ratio <= 0.22):
                continue
            if not (2 <= cur_rows <= int(roi_h * 0.55)):
                continue
            if cur_span < 0.14:
                continue

            # 2. Temporal delta (must newly appear relative to t - 2.0s)
            if not (prev_ratio < 0.0025 or cur_ratio >= prev_ratio * 2.5 + 0.003):
                continue

            # 3. Static screen rejection (hangar / tech tree / tactical map)
            motion = float(
                np.mean(
                    np.abs(frames[i].astype(np.float32) - frames[i - 2].astype(np.float32))
                )
            )
            if motion < 4.5:
                continue

            # 4. Death screen card rejection
            if _is_death_screen(frames[i]):
                continue

            # 5. Classify vehicle from frame 1.0s before banner (avoids post-kill camera cut)
            veh = classify_vehicle_from_frame(frames[i - 2])
            if veh == "unknown":
                veh = mid_vehicle
            return round(start_t + (i / float(fps_sample)), 3), veh

        return None, mid_vehicle


GAME_DETECTORS: dict[str, type[GameDetector]] = {
    "generic": GenericGameDetector,
    "war_thunder": WarThunderGameDetector,
}


def get_game_detector(profile: str = "generic") -> GameDetector:
    """Instantiate the registered GameDetector for `profile`, defaulting to 'generic'."""
    key = (profile or "generic").strip().lower()
    cls = GAME_DETECTORS.get(key, GenericGameDetector)
    return cls()


def inspect_candidate_visual(
    video_path: Path,
    center_sec: float,
    video_width: int,
    video_height: int,
    window_before: float = 4.0,
    window_after: float = 4.0,
    game_profile: str = "war_thunder",
) -> tuple[float | None, str]:
    """Backward-compatible wrapper delegating visual inspection to a GameDetector profile."""
    detector = get_game_detector(game_profile)
    return detector.inspect_candidate(
        video_path=video_path,
        center_sec=center_sec,
        video_width=video_width,
        video_height=video_height,
        window_before=window_before,
        window_after=window_after,
    )


def detect_visual_kill_banner(
    video_path: Path,
    center_sec: float,
    video_width: int,
    video_height: int,
    window_before: float = 4.0,
    window_after: float = 4.0,
) -> float | None:
    """Backward-compatible wrapper returning the detected kill timestamp or None."""
    ts, _ = inspect_candidate_visual(
        video_path=video_path,
        center_sec=center_sec,
        video_width=video_width,
        video_height=video_height,
        window_before=window_before,
        window_after=window_after,
    )
    return ts


def _group_bursts(
    per_sec_items: list[dict[str, Any]],
    max_gap_sec: int = 3,
    min_bursts_for_peak_only: int = 6,
) -> list[dict[str, Any]]:
    """Group aksiyon_piki seconds into bursts, falling back to top peak_100ms_dbfs seconds."""
    ordered = sorted(per_sec_items, key=lambda item: int(item["saniye"]))
    peak_items = [item for item in ordered if item.get("aksiyon_piki")]

    def _cluster(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not items:
            return []
        clusters: list[list[dict[str, Any]]] = [[items[0]]]
        for item in items[1:]:
            if int(item["saniye"]) - int(clusters[-1][-1]["saniye"]) <= max_gap_sec:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        bursts: list[dict[str, Any]] = []
        for group in clusters:
            best = max(group, key=lambda x: float(x.get("peak_100ms_dbfs", -70.0)))
            bursts.append(
                {
                    "peak_sec": float(best["saniye"]),
                    "peak_db": float(best.get("peak_100ms_dbfs", -70.0)),
                    "burst_len": len(group),
                }
            )
        return bursts

    bursts = _cluster(peak_items)
    if len(bursts) < min_bursts_for_peak_only and ordered:
        by_db = sorted(ordered, key=lambda x: float(x.get("peak_100ms_dbfs", -70.0)), reverse=True)
        top_n = max(12, min(len(by_db), max(20, len(by_db) // 10)))
        top_items = sorted(by_db[:top_n], key=lambda x: int(x["saniye"]))
        bursts = _cluster(top_items)

    return bursts


def _mic_reaction_bonus(transcript: TranscriptResult | None, peak_sec: float) -> float:
    if transcript is None or not transcript.segments:
        return 0.0
    for seg in transcript.segments:
        if seg.end < peak_sec - 1.5:
            continue
        if seg.start > peak_sec + 3.0:
            break
        txt = seg.text.strip()
        if any(ch in txt for ch in ("!", "?", "！", "？")):
            return 0.45
        if len(txt.split()) <= 8:
            return 0.30
        return 0.15
    return 0.0


def _collect_words(transcript: TranscriptResult | None) -> list[WordTimestamp]:
    if transcript is None or not transcript.segments:
        return []
    words: list[WordTimestamp] = []
    for seg in transcript.segments:
        if seg.words:
            words.extend(seg.words)
        elif seg.text.strip():
            words.append(
                WordTimestamp(word=seg.text.strip(), start=seg.start, end=seg.end, probability=0.9)
            )
    words.sort(key=lambda w: w.start)
    return words


def _snap_clip_to_word_boundaries(
    start_sec: float,
    end_sec: float,
    words: list[WordTimestamp],
    duration_sec: float,
) -> tuple[float, float]:
    """Align micro-clip start/end to natural Whisper word/pause boundaries.
    - Start flex: [-1.0s, +0.5s]
    - End flex:   up to +1.4s (never chops mid-word or mid-clause when avoidable)
    If no speech overlaps [start - 0.5, end + 0.5], leaves bounds untouched.
    """
    if not words:
        return round(start_sec, 3), round(end_sec, 3)

    overlapping = [w for w in words if w.end >= start_sec - 0.5 and w.start <= end_sec + 0.5]
    if not overlapping:
        return round(start_sec, 3), round(end_sec, 3)

    new_start = start_sec
    new_end = end_sec

    # --- START SNAP ---
    cut_start_word = next((w for w in words if w.start < start_sec < w.end), None)
    if cut_start_word is not None:
        # Walk back up to 1.0s to find a natural pause >= 0.18s or sentence start
        best_s = max(0.0, cut_start_word.start - 0.04)
        idx = words.index(cut_start_word)
        j = idx
        while j > 0:
            prev_w = words[j - 1]
            cur_w = words[j]
            if cur_w.start < start_sec - 1.0:
                break
            gap = cur_w.start - prev_w.end
            if gap >= 0.18 or prev_w.word.endswith((".", "!", "?", "。", "！", "？")):
                best_s = max(0.0, cur_w.start - 0.04)
                break
            best_s = max(0.0, prev_w.start - 0.04)
            j -= 1
        if start_sec - 1.0 <= best_s <= start_sec + 0.5:
            new_start = best_s
    else:
        # Prefer starting slightly after a nearby pause within [start - 0.25, start + 0.5]
        for k, w in enumerate(words):
            if w.start < start_sec - 0.25:
                continue
            if w.start > start_sec + 0.5:
                break
            if k == 0 or (w.start - words[k - 1].end) >= 0.18:
                new_start = max(0.0, w.start - 0.04)
                break

    # --- END SNAP ---
    end_limit = min(duration_sec, end_sec + 1.4)
    cut_end_word = next((w for w in words if w.start < end_sec < w.end), None)
    if cut_end_word is not None:
        idx = words.index(cut_end_word)
        best_e = min(end_limit, cut_end_word.end + 0.08)
        j = idx
        while j < len(words):
            cw = words[j]
            if cw.end > end_limit:
                break
            best_e = min(duration_sec, cw.end + 0.08)
            if cw.word.endswith((".", "!", "?", "。", "！", "？")):
                break
            if j + 1 < len(words) and (words[j + 1].start - cw.end) >= 0.20:
                break
            j += 1
        new_end = best_e
    else:
        # If speech continues right after end_sec inside +1.4s, finish the short clause cleanly
        next_idx = next((k for k, w in enumerate(words) if w.start >= end_sec), None)
        if next_idx is not None:
            prev_word = words[next_idx - 1] if next_idx > 0 else None
            first_after = words[next_idx]
            prev_ended_sentence = bool(
                prev_word and prev_word.word.endswith((".", "!", "?", "。", "！", "？"))
            )
            if not prev_ended_sentence and (first_after.start - end_sec) < 0.22 and first_after.end <= end_limit:
                j = next_idx
                best_e = end_sec
                while j < len(words):
                    cw = words[j]
                    if cw.end > end_limit:
                        break
                    best_e = min(duration_sec, cw.end + 0.08)
                    if cw.word.endswith((".", "!", "?", "。", "！", "？")):
                        break
                    if j + 1 < len(words) and (words[j + 1].start - cw.end) >= 0.20:
                        break
                    j += 1
                new_end = best_e

    new_start = max(0.0, round(new_start, 3))
    new_end = min(duration_sec, max(new_start + 1.0, round(new_end, 3)))
    return new_start, new_end


def _merge_rapid_kills(hits: list[MontageHit], max_gap_sec: float = 4.0) -> list[MontageHit]:
    """Merge consecutive visually confirmed kills <= max_gap_sec apart into one continuous Multi-Kill clip."""
    if not hits:
        return []
    ordered = sorted(hits, key=lambda h: h.peak_sec)
    merged: list[MontageHit] = [ordered[0]]
    for cand in ordered[1:]:
        prev = merged[-1]
        if (
            prev.visual_confirmed
            and cand.visual_confirmed
            and (cand.peak_sec - prev.peak_sec) <= max_gap_sec
            and (
                prev.vehicle_type == cand.vehicle_type
                or "unknown" in (prev.vehicle_type, cand.vehicle_type)
            )
        ):
            total_k = max(1, prev.kill_count) + max(1, cand.kill_count)
            veh = prev.vehicle_type if prev.vehicle_type != "unknown" else cand.vehicle_type
            merged[-1] = MontageHit(
                start_sec=min(prev.start_sec, cand.start_sec),
                end_sec=max(prev.end_sec, cand.end_sec),
                peak_sec=cand.peak_sec,
                score=round(prev.score + cand.score + 0.8, 4),
                visual_confirmed=True,
                label="Multi-Kill",
                reason=f"{total_k}x Multi-Kill ({format_hh_mm_ss(prev.peak_sec)}–{format_hh_mm_ss(cand.peak_sec)})",
                vehicle_type=veh,
                kill_count=total_k,
            )
        else:
            merged.append(cand)
    return merged


def _merge_nearby_generic_hits(
    hits: list[MontageHit],
    duration_sec: float,
    max_gap_sec: float = 3.0,
    min_clip_sec: float = 5.5,
    max_clip_sec: float = 9.0,
) -> list[MontageHit]:
    """Merge nearby generic action hits into cohesive 5.5-9.0s blocks."""
    if not hits:
        return []
    ordered = sorted(hits, key=lambda h: h.start_sec)
    merged: list[MontageHit] = [ordered[0]]
    for cand in ordered[1:]:
        prev = merged[-1]
        combined_end = max(prev.end_sec, cand.end_sec)
        if (cand.start_sec - prev.end_sec) <= max_gap_sec and (combined_end - prev.start_sec) <= max_clip_sec:
            merged[-1] = MontageHit(
                start_sec=round(prev.start_sec, 3),
                end_sec=round(combined_end, 3),
                peak_sec=cand.peak_sec if cand.score >= prev.score else prev.peak_sec,
                score=round(max(prev.score, cand.score) + 0.4, 4),
                visual_confirmed=prev.visual_confirmed or cand.visual_confirmed,
                label=prev.label if prev.visual_confirmed else cand.label,
                reason=f"{prev.reason} + {cand.reason}",
                vehicle_type="generic",
                kill_count=0,
            )
        else:
            merged.append(cand)

    normalized: list[MontageHit] = []
    eff_min = min(min_clip_sec, duration_sec) if duration_sec > 0 else min_clip_sec
    for h in merged:
        s_sec = max(0.0, h.start_sec)
        e_sec = min(duration_sec, h.end_sec) if duration_sec > 0 else h.end_sec
        cur_dur = e_sec - s_sec
        if cur_dur < eff_min:
            need = eff_min - cur_dur
            s_sec = max(0.0, s_sec - need / 2.0)
            e_sec = min(duration_sec, s_sec + eff_min) if duration_sec > 0 else (s_sec + eff_min)
            if (e_sec - s_sec) < eff_min:
                s_sec = max(0.0, e_sec - eff_min)
        elif cur_dur > max_clip_sec:
            s_sec = max(0.0, h.peak_sec - max_clip_sec * 0.58)
            e_sec = min(duration_sec, s_sec + max_clip_sec) if duration_sec > 0 else (s_sec + max_clip_sec)
            if (e_sec - s_sec) < max_clip_sec:
                s_sec = max(0.0, e_sec - max_clip_sec)
        normalized.append(
            MontageHit(
                start_sec=round(s_sec, 3),
                end_sec=round(e_sec, 3),
                peak_sec=h.peak_sec,
                score=h.score,
                visual_confirmed=h.visual_confirmed,
                label=h.label,
                reason=h.reason,
                vehicle_type=h.vehicle_type,
                kill_count=h.kill_count,
            )
        )
    return normalized


def build_montage_sequences(
    video_path: Path,
    action_energy: dict[str, Any],
    transcript: TranscriptResult | None,
    video_width: int,
    video_height: int,
    duration_sec: float,
    target_min_sec: float = 25.0,
    target_max_sec: float = 48.0,
    max_montages: int = 3,
    enable_visual_check: bool = True,
    game_profile: str = "generic",
    progress_callback: Callable[[float], None] | None = None,
) -> list[MontageSequence]:
    """Build 1..max_montages cohesive action/kill montages in strict chronological order."""
    per_sec = action_energy.get("saniye_bazli") or []
    if not per_sec or duration_sec <= 0.0:
        return []

    detector = get_game_detector(game_profile)
    is_generic = not detector.group_by_vehicle
    generic_min_clip = 5.5
    generic_max_clip = 9.0

    bursts = _group_bursts(per_sec, max_gap_sec=3)
    if not bursts:
        return []

    words = _collect_words(transcript)

    scored_events: list[dict[str, Any]] = []
    for b in bursts:
        p_sec = float(b["peak_sec"])
        p_db = float(b["peak_db"])
        norm_db = min(1.0, max(0.0, (p_db + 70.0) / 70.0))
        len_bonus = min(0.5, float(b["burst_len"]) * 0.1)
        mic_bonus = _mic_reaction_bonus(transcript, p_sec)
        scored_events.append(
            {
                "peak_sec": p_sec,
                "peak_db": p_db,
                "burst_len": int(b["burst_len"]),
                "score": round(norm_db + len_bonus + mic_bonus, 4),
            }
        )

    scored_events.sort(key=lambda e: e["score"], reverse=True)
    max_candidates = 60 if enable_visual_check else max(35, int(duration_sec // 30))
    top_candidates: list[dict[str, Any]] = []
    for ev in scored_events:
        if len(top_candidates) >= max_candidates:
            break
        if any(abs(ev["peak_sec"] - prev["peak_sec"]) < 3.5 for prev in top_candidates):
            continue
        top_candidates.append(ev)

    hits: list[MontageHit] = []
    can_visual = enable_visual_check and video_path.is_file()
    total_cands = max(1, len(top_candidates))

    for idx, ev in enumerate(top_candidates):
        check_cancelled("shorts_montage")
        p_sec = ev["peak_sec"]

        # Drop sponsor / commercial ad windows before spending time on visual checks
        if _is_sponsor_window(transcript, max(0.0, p_sec - 4.0), min(duration_sec, p_sec + 4.0)):
            if progress_callback is not None:
                progress_callback((idx + 1) / total_cands)
            continue

        t_event: float | None = None
        veh_type = "generic" if is_generic else "unknown"
        if can_visual:
            t_event, veh_type = detector.inspect_candidate(
                video_path=video_path,
                center_sec=p_sec,
                video_width=video_width,
                video_height=video_height,
                window_before=4.0,
                window_after=4.0,
            )

        if t_event is not None:
            if is_generic:
                s_sec = max(0.0, round(t_event - 3.8, 3))
                e_sec = min(duration_sec, round(t_event + 2.7, 3))
                hit_label = "Highlight"
                hit_kills = 0
                hit_reason = f"Dynamic highlight @ {format_hh_mm_ss(t_event)} ({ev['peak_db']:.1f} dBFS)"
            else:
                s_sec = max(0.0, round(t_event - 2.6, 3))
                e_sec = min(duration_sec, round(t_event + 1.3, 3))
                hit_label = "Kill"
                hit_kills = 1
                hit_reason = f"Kill @ {format_hh_mm_ss(t_event)} ({ev['peak_db']:.1f} dBFS, {veh_type})"
            if e_sec - s_sec >= 1.5:
                hits.append(
                    MontageHit(
                        start_sec=s_sec,
                        end_sec=e_sec,
                        peak_sec=t_event,
                        score=round(ev["score"] + 1.5, 4),
                        visual_confirmed=True,
                        label=hit_label,
                        reason=hit_reason,
                        vehicle_type=veh_type,
                        kill_count=hit_kills,
                    )
                )
        elif not (can_visual and is_generic):
            # In generic mode with visual check enabled, reject unconfirmed/filtered candidates outright
            if is_generic:
                s_sec = max(0.0, round(p_sec - 3.8, 3))
                e_sec = min(duration_sec, round(p_sec + 2.7, 3))
            else:
                s_sec = max(0.0, round(p_sec - 2.4, 3))
                e_sec = min(duration_sec, round(p_sec + 1.6, 3))
            if e_sec - s_sec >= 1.5:
                hits.append(
                    MontageHit(
                        start_sec=s_sec,
                        end_sec=e_sec,
                        peak_sec=p_sec,
                        score=ev["score"],
                        visual_confirmed=False,
                        label="Action",
                        reason=f"Audio peak @ {format_hh_mm_ss(p_sec)} ({ev['peak_db']:.1f} dBFS, {ev['burst_len']}s)",
                        vehicle_type=veh_type,
                        kill_count=0,
                    )
                )

        if progress_callback is not None:
            progress_callback((idx + 1) / total_cands)

    if not hits:
        return []

    if is_generic:
        hits = _merge_nearby_generic_hits(
            hits,
            duration_sec=duration_sec,
            max_gap_sec=3.0,
            min_clip_sec=generic_min_clip,
            max_clip_sec=generic_max_clip,
        )
    else:
        hits = _merge_rapid_kills(hits, max_gap_sec=4.0)

    # Pure kill rule: for kill-based profiles with >= 3 confirmed kills, drop filler [Action] clips
    confirmed_hits = [h for h in hits if h.visual_confirmed]
    use_pure_confirmed = detector.group_by_vehicle and len(confirmed_hits) >= 3
    working_hits = confirmed_hits if use_pure_confirmed else hits

    # Snap every clip cleanly to Whisper word/pause boundaries and re-verify sponsor blacklist
    snapped_hits: list[MontageHit] = []
    for h in working_hits:
        s_new, e_new = _snap_clip_to_word_boundaries(h.start_sec, h.end_sec, words, duration_sec)
        if is_generic:
            eff_min = min(generic_min_clip, duration_sec)
            if (e_new - s_new) > generic_max_clip:
                s_new = max(0.0, round(h.peak_sec - generic_max_clip * 0.58, 3))
                e_new = min(duration_sec, round(s_new + generic_max_clip, 3))
                if (e_new - s_new) < generic_max_clip:
                    s_new = max(0.0, round(e_new - generic_max_clip, 3))
            elif (e_new - s_new) < eff_min:
                need = eff_min - (e_new - s_new)
                s_new = max(0.0, round(s_new - need / 2.0, 3))
                e_new = min(duration_sec, round(s_new + eff_min, 3))
                if (e_new - s_new) < eff_min:
                    s_new = max(0.0, round(e_new - eff_min, 3))
        if _is_sponsor_window(transcript, s_new, e_new):
            continue
        snapped_hits.append(
            MontageHit(
                start_sec=s_new,
                end_sec=e_new,
                peak_sec=h.peak_sec,
                score=h.score,
                visual_confirmed=h.visual_confirmed,
                label=h.label,
                reason=h.reason,
                vehicle_type=h.vehicle_type,
                kill_count=h.kill_count,
            )
        )

    if not snapped_hits:
        return []

    # Group by vehicle type only when the active detector supports vehicle separation
    active_groups: list[tuple[str, list[MontageHit]]] = []
    if detector.group_by_vehicle:
        by_vehicle: dict[str, list[MontageHit]] = {"plane": [], "tank": []}
        unknown_hits: list[MontageHit] = []
        for h in snapped_hits:
            if h.vehicle_type in by_vehicle:
                by_vehicle[h.vehicle_type].append(h)
            else:
                unknown_hits.append(h)

        for vt in ("plane", "tank"):
            if by_vehicle[vt]:
                active_groups.append((vt, by_vehicle[vt]))
        if unknown_hits:
            if active_groups:
                dominant = max(active_groups, key=lambda g: len(g[1]))[0]
                if not use_pure_confirmed:
                    by_vehicle[dominant].extend(unknown_hits)
            else:
                active_groups.append(("unknown", unknown_hits))
    else:
        active_groups.append(("generic", snapped_hits))

    # Build candidate montage clusters per vehicle group
    lang_key = ((transcript.language if transcript else None) or "tr").lower()[:2]
    tpl = _MONTAGE_TEMPLATES.get(lang_key, _MONTAGE_TEMPLATES["en"])

    window_len = 540.0  # 9-min match cluster
    cluster_candidates: list[tuple[float, str, float, float, list[MontageHit]]] = []

    for veh_key, grp_hits in active_groups:
        grp_chrono = sorted(grp_hits, key=lambda h: h.start_sec)
        for anchor in grp_chrono:
            w_start = anchor.start_sec
            w_end = min(duration_sec, w_start + window_len)
            members = [h for h in grp_chrono if w_start <= h.start_sec <= w_end]
            if not members:
                continue
            cluster_score = sum(
                m.score for m in sorted(members, key=lambda x: x.score, reverse=True)[:12]
            )
            cluster_candidates.append((cluster_score, veh_key, w_start, w_end, members))

    cluster_candidates.sort(key=lambda c: c[0], reverse=True)

    sequences: list[MontageSequence] = []
    used_ranges: list[tuple[float, float]] = []
    min_piece_dur = generic_min_clip if (is_generic and duration_sec >= generic_min_clip) else 1.0

    for _, veh_key, w_start, w_end, members in cluster_candidates:
        if len(sequences) >= max_montages:
            break
        if any(not (w_end + 30.0 <= us or w_start >= ue + 30.0) for us, ue in used_ranges):
            continue

        chosen: list[MontageHit] = []
        total_dur = 0.0
        for cand in sorted(members, key=lambda h: h.score, reverse=True):
            if is_generic and len(chosen) >= 7:
                break
            if any(
                not (cand.end_sec <= ex.start_sec or cand.start_sec >= ex.end_sec)
                for ex in chosen
            ):
                continue
            cand_dur = cand.end_sec - cand.start_sec
            if total_dur + cand_dur > target_max_sec:
                if total_dur >= target_min_sec:
                    continue
                remaining = target_max_sec - total_dur
                if remaining < (generic_min_clip if is_generic else 2.0):
                    break
                cand = MontageHit(
                    start_sec=cand.start_sec,
                    end_sec=round(cand.start_sec + remaining, 3),
                    peak_sec=cand.peak_sec,
                    score=cand.score,
                    visual_confirmed=cand.visual_confirmed,
                    label=cand.label,
                    reason=cand.reason,
                    vehicle_type=cand.vehicle_type,
                    kill_count=cand.kill_count,
                )
                cand_dur = cand.end_sec - cand.start_sec
            chosen.append(cand)
            total_dur += cand_dur
            if total_dur >= target_max_sec:
                break

        if not chosen:
            continue

        # Strict chronological sort & overlap trim
        chosen.sort(key=lambda h: (h.start_sec, h.end_sec))
        trimmed: list[MontageHit] = []
        for h in chosen:
            s_sec = h.start_sec
            e_sec = h.end_sec
            if trimmed and s_sec < trimmed[-1].end_sec:
                s_sec = trimmed[-1].end_sec
            if e_sec - s_sec < min_piece_dur:
                continue
            trimmed.append(
                MontageHit(
                    start_sec=round(s_sec, 3),
                    end_sec=round(e_sec, 3),
                    peak_sec=h.peak_sec,
                    score=h.score,
                    visual_confirmed=h.visual_confirmed,
                    label=h.label,
                    reason=h.reason,
                    vehicle_type=h.vehicle_type,
                    kill_count=h.kill_count,
                )
            )

        if not trimmed:
            continue

        # Reject ultra-short leftovers when we already have a strong montage
        seq_dur = round(sum(h.duration_sec for h in trimmed), 2)
        min_accept = 10.0 if (use_pure_confirmed or len(sequences) == 0) else 20.0
        if seq_dur < min_accept:
            continue

        # Always keep montage clips strictly chronological (no forward/backward score jumping)
        ordered_hits = sorted(trimmed, key=lambda h: (h.start_sec, h.end_sec))

        kill_total = sum(h.kill_count for h in ordered_hits if h.visual_confirmed)
        seq_idx = len(sequences) + 1
        win_start = ordered_hits[0].start_sec
        win_end = ordered_hits[-1].end_sec
        win_str = f"{format_hh_mm_ss(win_start)} - {format_hh_mm_ss(win_end)}"

        title = (
            tpl["title"].format(idx=seq_idx, kills=kill_total)
            if kill_total > 0
            else tpl["title_no_kill"].format(idx=seq_idx, hits=len(ordered_hits))
        )
        if detector.group_by_vehicle and veh_key not in ("unknown", "generic"):
            reason = tpl["reason_kills"].format(
                window=win_str, hits=len(ordered_hits), kills=kill_total, vehicle=veh_key
            )
        else:
            reason = tpl["reason_generic"].format(
                window=win_str, hits=len(ordered_hits)
            )
        hit_lines = [
            f"- {format_hh_mm_ss(h.start_sec)} -> {format_hh_mm_ss(h.end_sec)} [{h.label}] {h.reason}"
            for h in ordered_hits
        ]
        tags_str = tpl["tags"] + (f" {detector.extra_tags}" if detector.extra_tags else "")
        description = f"{reason}\n\n" + "\n".join(hit_lines) + f"\n\n{tags_str}"

        sequences.append(
            MontageSequence(
                hits=ordered_hits,
                total_duration_sec=seq_dur,
                window_start_sec=win_start,
                window_end_sec=win_end,
                title=title,
                description=description,
                reason=reason,
                vehicle_type=veh_key,
            )
        )
        used_ranges.append((win_start, win_end))

    if progress_callback is not None:
        progress_callback(1.0)
    return sequences


def build_montage_nle_plan(
    video_path: Path,
    sequence: MontageSequence,
    tracks: dict[str, Any],
) -> dict[str, Any]:
    """Build a plan dictionary directly compatible with DaVinci FCPXML & Premiere XMEML exporters."""
    clips = [
        {
            "klip_no": idx,
            "start_sec": h.start_sec,
            "end_sec": h.end_sec,
            "sure_sn": h.duration_sec,
            "etiket": "Aksiyon",
            "sebep": f"[{h.label}] {h.reason}",
        }
        for idx, h in enumerate(sequence.hits, start=1)
    ]
    return {
        "video_adi": video_path.name,
        "video_yolu": str(video_path.resolve()),
        "profil": "montage",
        "ses_kanallari": {
            "mikrofon_kanal_no": int(tracks.get("mikrofon_kanal_no", 1)),
            "oyun_kanal_no": int(tracks.get("oyun_kanal_no", 1)),
            "ikincil_konusma_kanal_no": tracks.get("ikincil_konusma_kanal_no"),
            "miks_kanal_no": tracks.get("miks_kanal_no"),
            "toplam_ses_akisi": len(tracks.get("kanallar") or []),
        },
        "klipler": clips,
    }


def build_short_nle_plan(
    video_path: Path,
    clip: Any,
    tracks: dict[str, Any],
    reframe_shots: list[Any] | None = None,
    facecam_layout: Any | None = None,
) -> dict[str, Any]:
    """Build a plan dict compatible with DaVinci FCPXML & Premiere XMEML exporters.
    - When `facecam_layout` is provided (`split_facecam` mode), attaches 2-layer V1+V2 metadata.
    - When `reframe_shots` are provided (`podcast` mode), emits one sub-clip per camera cut.
    """
    base_s = float(clip.start_sec)
    base_e = float(clip.end_sec)
    title = str(getattr(clip, "title", "") or "Short")

    if facecam_layout is not None:
        clips = [
            {
                "klip_no": 1,
                "start_sec": base_s,
                "end_sec": base_e,
                "sure_sn": round(max(0.0, base_e - base_s), 3),
                "etiket": "Anlatim",
                "sebep": f"{title} [Split Facecam: {facecam_layout.corner}]",
                "layout_type": "split_facecam",
                "split_facecam": {
                    "cam_box": list(facecam_layout.cam_box),
                    "corner": str(facecam_layout.corner),
                    "main_crop_x": float(facecam_layout.main_crop_x),
                    "top_height": 1416,
                    "bottom_height": 500,
                    "content_box": None,
                },
            }
        ]
    else:
        valid_shots = [s for s in (reframe_shots or []) if float(s.end_sec) > float(s.start_sec)]
        if valid_shots:
            clips = []
            for idx, shot in enumerate(valid_shots, start=1):
                s_sec = round(base_s + max(0.0, float(shot.start_sec)), 3)
                e_sec = round(min(base_e, base_s + float(shot.end_sec)), 3)
                if e_sec <= s_sec:
                    continue
                cx = round(float(shot.crop_x), 4)
                ltype = getattr(shot, "layout_type", "studio_full")
                cam_box = getattr(shot, "cam_box", None)
                content_box = getattr(shot, "content_box", None)
                entry: dict[str, Any] = {
                    "klip_no": idx,
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "sure_sn": round(e_sec - s_sec, 3),
                    "etiket": "Anlatim",
                    "sebep": f"{title} [{ltype} x={cx:.2f}]",
                    "crop_x": cx,
                    "layout_type": ltype,
                }
                if content_box is not None:
                    entry["content_box"] = list(content_box)
                if ltype == "split_facecam" and cam_box is not None:
                    entry["split_facecam"] = {
                        "cam_box": list(cam_box),
                        "corner": str(getattr(shot, "corner", "") or "bottom_right"),
                        "main_crop_x": cx,
                        "top_height": 1416,
                        "bottom_height": 500,
                        "content_box": list(content_box) if content_box is not None else None,
                    }
                clips.append(entry)
        else:
            clips = [
                {
                    "klip_no": 1,
                    "start_sec": base_s,
                    "end_sec": base_e,
                    "sure_sn": round(max(0.0, base_e - base_s), 3),
                    "etiket": "Anlatim",
                    "sebep": title,
                }
            ]

    return {
        "video_adi": video_path.name,
        "video_yolu": str(video_path.resolve()),
        "profil": "shorts",
        "ses_kanallari": {
            "mikrofon_kanal_no": int(tracks.get("mikrofon_kanal_no", 1)),
            "oyun_kanal_no": int(tracks.get("oyun_kanal_no", 1)),
            "ikincil_konusma_kanal_no": tracks.get("ikincil_konusma_kanal_no"),
            "miks_kanal_no": tracks.get("miks_kanal_no"),
            "toplam_ses_akisi": len(tracks.get("kanallar") or []),
        },
        "klipler": clips,
    }
