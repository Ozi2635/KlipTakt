"""Action / Kill Montage Shorts generator (YAK9 SHORT style).
Combines audio action peaks, microphone reactions, and temporal-delta War Thunder
kill-banner HUD verification with static/hangar/death-card rejection, plane/tank
vehicle consistency, multi-kill merging, Whisper word-boundary snapping, and
Hook -> Chronological Body sequencing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import threading
from typing import Any, Callable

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
        "tags": "#shorts #montaj #aksiyon #warthunder",
        "reason": "{window} aralığından {hits} klip ({kills} görsel vuruş onayı, araç: {vehicle}).",
    },
    "en": {
        "title": "Action Montage #{idx} ({kills} kills)",
        "title_no_kill": "Action Montage #{idx} ({hits} hits)",
        "tags": "#shorts #montage #highlights #warthunder",
        "reason": "{hits} clips from {window} ({kills} visual kill confirmations, vehicle: {vehicle}).",
    },
    "de": {
        "title": "Action-Montage #{idx} ({kills} Abschüsse)",
        "title_no_kill": "Action-Montage #{idx} ({hits} Szenen)",
        "tags": "#shorts #montage #highlights #warthunder",
        "reason": "{hits} Clips aus {window} ({kills} visuelle Abschuss-Bestätigungen, Fahrzeug: {vehicle}).",
    },
    "ru": {
        "title": "Экшен-монтаж #{idx} ({kills} фрагов)",
        "title_no_kill": "Экшен-монтаж #{idx} ({hits} моментов)",
        "tags": "#shorts #монтаж #хайлайты #warthunder",
        "reason": "{hits} клипов из {window} ({kills} подтверждённых фрагов, техника: {vehicle}).",
    },
    "zh": {
        "title": "高燃混剪 #{idx}（{kills} 次击杀）",
        "title_no_kill": "高燃混剪 #{idx}（{hits} 个瞬间）",
        "tags": "#shorts #混剪 #高能时刻 #warthunder",
        "reason": "来自 {window} 的 {hits} 个片段（{kills} 次视觉击杀确认，载具：{vehicle}）。",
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


def inspect_candidate_visual(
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

    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    start_t = max(0.0, center_sec - window_before)
    dur_t = max(1.0, window_before + window_after)

    if video_width >= video_height:
        out_w, out_h = 320, 180
        x0, x1 = int(out_w * 0.33), int(out_w * 0.67)
    else:
        out_w, out_h = 180, 320
        x0, x1 = int(out_w * 0.12), int(out_w * 0.88)
    y0, y1 = int(out_h * 0.12), int(out_h * 0.30)

    fps_sample = 2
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
        return None, "unknown"
    finally:
        if ctrl is not None:
            ctrl.unregister_proc(proc)
    reader.join(timeout=2.0)

    raw = b"".join(chunks)
    if ret != 0 or len(raw) < frame_size:
        return None, "unknown"

    n_frames = len(raw) // frame_size
    frames = [
        np.frombuffer(raw[i * frame_size : (i + 1) * frame_size], dtype=np.uint8).reshape(
            (out_h, out_w, 3)
        )
        for i in range(n_frames)
    ]

    mid_vehicle = classify_vehicle_from_frame(frames[len(frames) // 2])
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
    progress_callback: Callable[[float], None] | None = None,
) -> list[MontageSequence]:
    """Build 1..max_montages punchy kill/action montages with Hook -> Chronological Body ordering."""
    per_sec = action_energy.get("saniye_bazli") or []
    if not per_sec or duration_sec <= 0.0:
        return []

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
        t_kill: float | None = None
        veh_type = "unknown"
        if can_visual:
            t_kill, veh_type = inspect_candidate_visual(
                video_path=video_path,
                center_sec=p_sec,
                video_width=video_width,
                video_height=video_height,
                window_before=4.0,
                window_after=4.0,
            )

        if t_kill is not None:
            s_sec = max(0.0, round(t_kill - 2.6, 3))
            e_sec = min(duration_sec, round(t_kill + 1.3, 3))
            if e_sec - s_sec >= 1.5:
                hits.append(
                    MontageHit(
                        start_sec=s_sec,
                        end_sec=e_sec,
                        peak_sec=t_kill,
                        score=round(ev["score"] + 1.5, 4),
                        visual_confirmed=True,
                        label="Kill",
                        reason=f"Kill @ {format_hh_mm_ss(t_kill)} ({ev['peak_db']:.1f} dBFS, {veh_type})",
                        vehicle_type=veh_type,
                        kill_count=1,
                    )
                )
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

    # Merge rapid consecutive kills (<= 4.0s apart) into continuous Multi-Kill clips
    hits = _merge_rapid_kills(hits, max_gap_sec=4.0)

    # Pure kill rule: if >= 3 visually confirmed kills exist, drop ALL filler [Action] clips!
    confirmed_kills = [h for h in hits if h.visual_confirmed]
    use_pure_kills = len(confirmed_kills) >= 3
    working_hits = confirmed_kills if use_pure_kills else hits

    # Snap every clip cleanly to Whisper word/pause boundaries
    snapped_hits: list[MontageHit] = []
    for h in working_hits:
        s_new, e_new = _snap_clip_to_word_boundaries(h.start_sec, h.end_sec, words, duration_sec)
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

    # Group by vehicle type so planes and tanks are NEVER mixed inside the same montage
    by_vehicle: dict[str, list[MontageHit]] = {"plane": [], "tank": []}
    unknown_hits: list[MontageHit] = []
    for h in snapped_hits:
        if h.vehicle_type in by_vehicle:
            by_vehicle[h.vehicle_type].append(h)
        else:
            unknown_hits.append(h)

    active_groups: list[tuple[str, list[MontageHit]]] = []
    for vt in ("plane", "tank"):
        if by_vehicle[vt]:
            active_groups.append((vt, by_vehicle[vt]))
    if unknown_hits:
        if active_groups:
            # Assign unknown hits to the dominant group only if no conflict inside matching window
            dominant = max(active_groups, key=lambda g: len(g[1]))[0]
            if not use_pure_kills:
                by_vehicle[dominant].extend(unknown_hits)
        else:
            active_groups.append(("unknown", unknown_hits))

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

    for _, veh_key, w_start, w_end, members in cluster_candidates:
        if len(sequences) >= max_montages:
            break
        if any(not (w_end + 30.0 <= us or w_start >= ue + 30.0) for us, ue in used_ranges):
            continue

        chosen: list[MontageHit] = []
        total_dur = 0.0
        for cand in sorted(members, key=lambda h: h.score, reverse=True):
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
                if remaining < 2.0:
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

        # Chronological trim to ensure zero overlap
        chosen.sort(key=lambda h: h.start_sec)
        trimmed: list[MontageHit] = []
        for h in chosen:
            s_sec = h.start_sec
            e_sec = h.end_sec
            if trimmed and s_sec < trimmed[-1].end_sec:
                s_sec = trimmed[-1].end_sec
            if e_sec - s_sec < 1.0:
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
        min_accept = 10.0 if (use_pure_kills or len(sequences) == 0) else 20.0
        if seq_dur < min_accept:
            continue

        # Hook -> Chronological Body ordering: strongest hit opens the montage
        hook = max(trimmed, key=lambda h: h.score)
        ordered_hits = [hook] + [h for h in trimmed if h is not hook]

        kill_total = sum(h.kill_count for h in ordered_hits if h.visual_confirmed)
        seq_idx = len(sequences) + 1
        win_start = min(h.start_sec for h in ordered_hits)
        win_end = max(h.end_sec for h in ordered_hits)
        win_str = f"{format_hh_mm_ss(win_start)} - {format_hh_mm_ss(win_end)}"

        title = (
            tpl["title"].format(idx=seq_idx, kills=kill_total)
            if kill_total > 0
            else tpl["title_no_kill"].format(idx=seq_idx, hits=len(ordered_hits))
        )
        reason = tpl["reason"].format(
            window=win_str, hits=len(ordered_hits), kills=kill_total, vehicle=veh_key
        )
        hit_lines = [
            f"- {'[HOOK] ' if i == 0 else ''}{format_hh_mm_ss(h.start_sec)} -> {format_hh_mm_ss(h.end_sec)} [{h.label}] {h.reason}"
            for i, h in enumerate(ordered_hits)
        ]
        description = f"{reason}\n\n" + "\n".join(hit_lines) + f"\n\n{tpl['tags']}"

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
            "sebep": f"{'[HOOK] ' if idx == 1 else ''}[{h.label}] {h.reason}",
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
                "split_facecam": {
                    "cam_box": list(facecam_layout.cam_box),
                    "corner": str(facecam_layout.corner),
                    "main_crop_x": float(facecam_layout.main_crop_x),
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
                entry: dict[str, Any] = {
                    "klip_no": idx,
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "sure_sn": round(e_sec - s_sec, 3),
                    "etiket": "Anlatim",
                    "sebep": f"{title} [{ltype} x={cx:.2f}]",
                    "crop_x": cx,
                }
                if ltype == "split_facecam" and cam_box is not None:
                    entry["split_facecam"] = {
                        "cam_box": list(cam_box),
                        "corner": str(getattr(shot, "corner", "") or "bottom_right"),
                        "main_crop_x": cx,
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
            "miks_kanal_no": tracks.get("miks_kanal_no"),
            "toplam_ses_akisi": len(tracks.get("kanallar") or []),
        },
        "klipler": clips,
    }
