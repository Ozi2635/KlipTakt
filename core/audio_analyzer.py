"""Audio stream inspection (ffprobe + volumedetect), track role classification,
microphone silence detection, game/action energy peak analysis, and thumbnail extraction.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any

import numpy as np

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.cancellation import (
    check_cancelled,
    get_active_controller,
    wait_proc_cancellable,
)
from core.media_info import detect_is_vfr


def _mm_ss_floor(seconds: float) -> str:
    sec = max(0, int(max(0.0, seconds)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def probe_media(video_path: Path) -> dict[str, Any]:
    """Read exact container, video frame rate/timebase, and audio stream metadata via ffprobe."""
    _, ffprobe_bin = ensure_ffmpeg_in_path()
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path.resolve()),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        creationflags=SUBPROCESS_FLAGS,
    )
    raw = json.loads(res.stdout)

    duration_sec = round(float(raw.get("format", {}).get("duration", 0.0)), 3)
    file_size_mb = round(video_path.stat().st_size / (1024 * 1024), 1)
    width = 1920
    height = 1080
    codec_name: str | None = None
    r_frame_rate: str | None = None
    avg_frame_rate: str | None = None
    time_base: str | None = None
    fps_frac = Fraction(60, 1)
    nb_frames: int | None = None
    is_vfr = False

    audio_streams: list[dict[str, Any]] = []
    audio_idx = 0

    for stream in raw.get("streams", []):
        ctype = stream.get("codec_type")
        if ctype == "video" and codec_name is None:
            width = int(stream.get("width") or 1920)
            height = int(stream.get("height") or 1080)
            codec_name = stream.get("codec_name")
            r_frame_rate = stream.get("r_frame_rate")
            avg_frame_rate = stream.get("avg_frame_rate")
            time_base = stream.get("time_base")
            is_vfr = detect_is_vfr(r_frame_rate, avg_frame_rate)
            rate_str = r_frame_rate or avg_frame_rate or "60/1"
            if "/" in str(rate_str):
                num_s, den_s = str(rate_str).split("/", 1)
                if int(den_s) > 0:
                    fps_frac = Fraction(int(num_s), int(den_s))
            else:
                fps_frac = Fraction(str(rate_str)).limit_denominator(10000)
            if stream.get("nb_frames"):
                try:
                    nb_frames = int(stream["nb_frames"])
                except (TypeError, ValueError):
                    pass
        elif ctype == "audio":
            br_raw = stream.get("bit_rate")
            try:
                br = int(br_raw) if br_raw is not None else 0
            except (TypeError, ValueError):
                br = 0
            audio_streams.append(
                {
                    "akis_indeksi": audio_idx,
                    "kanal_no": audio_idx + 1,
                    "stream_index": stream.get("index"),
                    "ad": (stream.get("tags") or {}).get("name") or f"Track{audio_idx + 1}",
                    "codec": stream.get("codec_name"),
                    "sample_rate": int(stream.get("sample_rate") or 48000),
                    "channels": int(stream.get("channels") or 2),
                    "bit_rate": br,
                    "bit_rate_kbps": round(br / 1000.0, 1),
                }
            )
            audio_idx += 1

    fps_float = float(fps_frac)
    if nb_frames is None or nb_frames <= 0:
        nb_frames = max(1, int(round(duration_sec * fps_float)))
    if duration_sec <= 0.0:
        duration_sec = round(nb_frames / fps_float, 3)

    return {
        "video": {
            "sure_sn": duration_sec,
            "dosya_boyutu_mb": file_size_mb,
            "cozunurluk": f"{width}x{height}",
            "genislik": width,
            "yukseklik": height,
            "codec": codec_name,
            "r_frame_rate": r_frame_rate,
            "avg_frame_rate": avg_frame_rate,
            "fps": round(fps_float, 4),
            "fps_num": fps_frac.numerator,
            "fps_den": fps_frac.denominator,
            "time_base": time_base,
            "nb_frames": nb_frames,
            "is_vfr": is_vfr,
        },
        "ses_akislari": audio_streams,
    }


def volumedetect_stream(
    video_path: Path,
    audio_stream_index: int,
    max_scan_sec: float | None = None,
    start_offset_sec: float = 0.0,
) -> tuple[float | None, float | None]:
    """Measure mean_volume and max_volume (dB) of a single audio stream via FFmpeg volumedetect."""
    import shutil
    import tempfile

    ctrl = get_active_controller()
    check_cancelled("audio_analyze", ctrl)
    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    cmd = [ffmpeg_bin, "-v", "info"]
    if start_offset_sec > 0.0:
        cmd.extend(["-ss", f"{start_offset_sec:.2f}"])
    cmd.extend(["-i", str(video_path.resolve())])
    if max_scan_sec is not None and max_scan_sec > 0.0:
        cmd.extend(["-t", f"{max_scan_sec:.2f}"])
    cmd.extend(
        [
            "-map",
            f"0:a:{audio_stream_index}",
            "-vn",
            "-af",
            "volumedetect",
            "-f",
            "null",
            "NUL" if os.name == "nt" else "/dev/null",
        ]
    )
    work_dir = Path(tempfile.mkdtemp(prefix="kliptakt_vd_"))
    if ctrl is not None:
        ctrl.register_temp_dir(str(work_dir))
    err_log = work_dir / "vd_err.log"
    stderr_text = ""
    try:
        with open(err_log, "wb") as ef:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=ef,
                creationflags=SUBPROCESS_FLAGS,
            )
            if ctrl is not None:
                ctrl.register_proc(proc)
            try:
                wait_proc_cancellable(proc, stage="audio_analyze", controller=ctrl)
            finally:
                if ctrl is not None:
                    ctrl.unregister_proc(proc)
        if err_log.is_file():
            stderr_text = err_log.read_text(encoding="utf-8", errors="replace")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if ctrl is not None and not work_dir.exists():
            ctrl.unregister_temp_dir(str(work_dir))

    mean_v: float | None = None
    max_v: float | None = None
    m1 = re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB", stderr_text)
    m2 = re.search(r"max_volume:\s*(-?[\d.]+)\s*dB", stderr_text)
    if m1:
        mean_v = float(m1.group(1))
    if m2:
        max_v = float(m2.group(1))
    return mean_v, max_v


def _quick_multiwindow_volumedetect(
    video_path: Path,
    audio_stream_index: int,
    duration_sec: float,
) -> tuple[float | None, float | None]:
    """Fast (<1.5s) 3-window volumedetect for large 20-40 GB videos when dropped into the UI."""
    if duration_sec <= 180.0:
        return volumedetect_stream(video_path, audio_stream_index)

    offsets = [
        min(10.0, duration_sec * 0.05),
        max(0.0, duration_sec * 0.45),
        max(0.0, duration_sec * 0.80),
    ]
    means: list[float] = []
    maxes: list[float] = []
    for off in offsets:
        mean_v, max_v = volumedetect_stream(
            video_path,
            audio_stream_index,
            max_scan_sec=45.0,
            start_offset_sec=off,
        )
        if mean_v is not None:
            means.append(mean_v)
        if max_v is not None:
            maxes.append(max_v)

    final_mean = round(sum(means) / len(means), 2) if means else None
    final_max = round(max(maxes), 2) if maxes else None
    return final_mean, final_max


_SECONDARY_SPEECH_HINTS = (
    "discord",
    "friend",
    "arkadas",
    "arkadaş",
    "voice",
    "comms",
    "teamspeak",
    "party",
    "squad",
    "chat",
)
_MIX_HINTS = ("mix", "miks", "master", "all")


def detect_audio_tracks(
    video_path: Path,
    audio_streams: list[dict[str, Any]],
    mic_override: int | None = None,
    game_override: int | None = None,
    secondary_speech_override: int | None = None,
    quick_scan: bool = False,
    duration_sec: float = 0.0,
) -> dict[str, Any]:
    """Scan all audio tracks in parallel and classify them into mic / game / discord / mix / empty."""
    streams_copy = [dict(s) for s in audio_streams]
    if not streams_copy:
        return {
            "mikrofon_indeks": 0,
            "mikrofon_kanal_no": 1,
            "oyun_indeks": 0,
            "oyun_kanal_no": 1,
            "ikincil_konusma_indeks": None,
            "ikincil_konusma_kanal_no": None,
            "onerilen_ikincil_kanal_no": None,
            "miks_indeks": None,
            "miks_kanal_no": None,
            "kanallar": [],
        }

    def _measure(stream_info: dict[str, Any]) -> tuple[float | None, float | None]:
        check_cancelled("audio_analyze")
        idx = int(stream_info["akis_indeksi"])
        if quick_scan and duration_sec > 180.0:
            return _quick_multiwindow_volumedetect(video_path, idx, duration_sec)
        return volumedetect_stream(video_path, idx)

    check_cancelled("audio_analyze")
    with ThreadPoolExecutor(max_workers=max(1, min(4, len(streams_copy)))) as pool:
        measurements = list(pool.map(_measure, streams_copy))
    check_cancelled("audio_analyze")

    active_tracks: list[dict[str, Any]] = []
    for stream_info, (mean_v, max_v) in zip(streams_copy, measurements):
        stream_info["mean_volume_db"] = mean_v
        stream_info["max_volume_db"] = max_v
        stream_info["dinamik_aralik_db"] = (
            round(max_v - mean_v, 2) if (mean_v is not None and max_v is not None) else 0.0
        )
        is_empty = (max_v is None or max_v <= -80.0) or (0 < int(stream_info["bit_rate"]) < 5000)
        stream_info["bos_mu"] = is_empty
        stream_info["rol"] = "bos" if is_empty else "aktif"
        if not is_empty:
            active_tracks.append(stream_info)

    max_idx = len(streams_copy) - 1
    mic_idx = max(0, min(max_idx, (mic_override - 1))) if mic_override is not None else 0
    game_idx = max(0, min(max_idx, (game_override - 1))) if game_override is not None else 0
    sec_idx: int | None = None
    if secondary_speech_override is not None:
        cand_sec = max(0, min(max_idx, secondary_speech_override - 1))
        if cand_sec != mic_idx and cand_sec != game_idx:
            sec_idx = cand_sec

    explicit_indices = {
        idx
        for idx in (
            (mic_override - 1) if mic_override is not None else None,
            (game_override - 1) if game_override is not None else None,
            sec_idx,
        )
        if idx is not None
    }
    mix_idx: int | None = None

    if active_tracks and (mic_override is None or game_override is None):
        if len(active_tracks) >= 3:
            # Only classify a track as OBS Mix if explicitly named like a mix OR genuinely sums
            # another track's peak (matching max_volume_db within 0.2 dB with higher mean_volume_db).
            unassigned = [s for s in active_tracks if int(s["akis_indeksi"]) not in explicit_indices]
            named_mix = next(
                (
                    s
                    for s in unassigned
                    if any(h in str(s.get("ad", "")).lower() for h in _MIX_HINTS)
                ),
                None,
            )
            if named_mix is not None:
                mix_idx = int(named_mix["akis_indeksi"])
            elif unassigned:
                highest = max(
                    unassigned,
                    key=lambda s: (
                        s["mean_volume_db"] if s["mean_volume_db"] is not None else -999.0,
                        s["bit_rate"],
                    ),
                )
                h_max = highest.get("max_volume_db")
                h_mean = highest.get("mean_volume_db")
                if h_max is not None and h_mean is not None:
                    matching_other = any(
                        s is not highest
                        and s.get("max_volume_db") is not None
                        and abs(float(s["max_volume_db"]) - float(h_max)) <= 0.2
                        and (s.get("mean_volume_db") is None or float(h_mean) > float(s["mean_volume_db"]))
                        for s in active_tracks
                    )
                    if matching_other:
                        mix_idx = int(highest["akis_indeksi"])

            remaining = [
                s
                for s in active_tracks
                if int(s["akis_indeksi"]) != mix_idx and int(s["akis_indeksi"]) != sec_idx
            ]
            # When 3+ independent tracks are unassigned, keep explicitly Discord/friend-named
            # tracks out of primary mic/game auto-selection so they are cleanly suggested as 3rd track.
            auto_pool = remaining
            if len(remaining) >= 3 and (mic_override is None or game_override is None):
                non_sec = [
                    s
                    for s in remaining
                    if not any(h in str(s.get("ad", "")).lower() for h in _SECONDARY_SPEECH_HINTS)
                ]
                if len(non_sec) >= 2:
                    auto_pool = non_sec
            if len(auto_pool) >= 2:
                sorted_rem = sorted(auto_pool, key=lambda s: s["dinamik_aralik_db"], reverse=True)
                if mic_override is None:
                    mic_idx = int(sorted_rem[0]["akis_indeksi"])
                if game_override is None:
                    game_idx = int(sorted_rem[-1]["akis_indeksi"])
            elif len(remaining) == 1:
                if mic_override is None:
                    mic_idx = int(remaining[0]["akis_indeksi"])
                if game_override is None:
                    game_idx = int(remaining[0]["akis_indeksi"])
        elif len(active_tracks) == 2:
            sorted_act = sorted(active_tracks, key=lambda s: s["dinamik_aralik_db"], reverse=True)
            if mic_override is None:
                mic_idx = int(sorted_act[0]["akis_indeksi"])
            if game_override is None:
                game_idx = int(sorted_act[1]["akis_indeksi"])
        else:
            if mic_override is None:
                mic_idx = int(active_tracks[0]["akis_indeksi"])
            if game_override is None:
                game_idx = int(active_tracks[0]["akis_indeksi"])

    # Compute optional 3rd-track suggestion ONLY for videos with 3+ audio streams
    suggested_sec_no: int | None = None
    if len(streams_copy) >= 3:
        used = {mic_idx, game_idx}
        if mix_idx is not None:
            used.add(mix_idx)
        leftover = [s for s in active_tracks if int(s["akis_indeksi"]) not in used]
        if leftover:
            hinted = next(
                (
                    s
                    for s in leftover
                    if any(h in str(s.get("ad", "")).lower() for h in _SECONDARY_SPEECH_HINTS)
                    or str(s.get("ad", "")).strip().lower() == "track3"
                ),
                None,
            )
            chosen = hinted if hinted is not None else leftover[0]
            suggested_sec_no = int(chosen["kanal_no"])

    if sec_idx is not None and (sec_idx == mic_idx or sec_idx == game_idx):
        sec_idx = None
    if mix_idx is not None and mix_idx in {mic_idx, game_idx, sec_idx}:
        mix_idx = None

    for stream_info in streams_copy:
        if stream_info["bos_mu"]:
            continue
        idx = int(stream_info["akis_indeksi"])
        if idx == mic_idx and idx == game_idx:
            stream_info["rol"] = "mikrofon_ve_oyun"
        elif idx == mic_idx:
            stream_info["rol"] = "mikrofon"
        elif idx == game_idx:
            stream_info["rol"] = "oyun"
        elif sec_idx is not None and idx == sec_idx:
            stream_info["rol"] = "discord"
        elif idx == mix_idx:
            stream_info["rol"] = "miks"
        elif suggested_sec_no is not None and idx == (suggested_sec_no - 1) and stream_info["rol"] == "aktif":
            stream_info["rol"] = "discord"

    return {
        "mikrofon_indeks": mic_idx,
        "mikrofon_kanal_no": mic_idx + 1,
        "oyun_indeks": game_idx,
        "oyun_kanal_no": game_idx + 1,
        "ikincil_konusma_indeks": sec_idx,
        "ikincil_konusma_kanal_no": (sec_idx + 1) if sec_idx is not None else None,
        "onerilen_ikincil_kanal_no": suggested_sec_no,
        "miks_indeks": mix_idx,
        "miks_kanal_no": (mix_idx + 1) if mix_idx is not None else None,
        "kanallar": streams_copy,
    }


def analyze_mic_silences(
    audio_array: np.ndarray,
    sample_rate: int = 16000,
    min_silence_sec: float = 0.30,
) -> dict[str, Any]:
    """Vectorized 25ms-window silence interval detector on float32 mono audio."""
    win = int(sample_rate * 0.025)
    n_win = len(audio_array) // win
    if n_win == 0:
        return {
            "min_sessizlik_sn": min_silence_sec,
            "kullanilan_esik_dbfs": -45.0,
            "toplam_sessizlik_sayisi": 0,
            "toplam_sessizlik_suresi_sn": 0.0,
            "araliklar": [],
        }

    blocks = audio_array[: n_win * win].reshape((n_win, win))
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    dbfs = 20.0 * np.log10(rms + 1e-9)

    active = dbfs[dbfs > -65.0]
    if active.size > 0:
        p90 = float(np.percentile(active, 90))
        threshold = max(-52.0, min(-34.0, round(p90 - 20.0, 2)))
    else:
        threshold = -45.0

    silent_mask = dbfs < threshold
    min_windows = max(1, int(round(min_silence_sec / 0.025)))

    intervals: list[dict[str, float]] = []
    total_sec = 0.0
    start_idx: int | None = None

    for idx, is_silent in enumerate(silent_mask):
        if is_silent and start_idx is None:
            start_idx = idx
        elif not is_silent and start_idx is not None:
            if (idx - start_idx) >= min_windows:
                s_sec = round(start_idx * 0.025, 3)
                e_sec = round(idx * 0.025, 3)
                dur = round(e_sec - s_sec, 3)
                total_sec += dur
                intervals.append({"baslangic": s_sec, "bitis": e_sec, "sure": dur})
            start_idx = None

    if start_idx is not None and (len(silent_mask) - start_idx) >= min_windows:
        s_sec = round(start_idx * 0.025, 3)
        e_sec = round(len(silent_mask) * 0.025, 3)
        dur = round(e_sec - s_sec, 3)
        total_sec += dur
        intervals.append({"baslangic": s_sec, "bitis": e_sec, "sure": dur})

    return {
        "min_sessizlik_sn": min_silence_sec,
        "kullanilan_esik_dbfs": threshold,
        "toplam_sessizlik_sayisi": len(intervals),
        "toplam_sessizlik_suresi_sn": round(total_sec, 3),
        "araliklar": intervals,
    }


def silences_to_speech_intervals(
    silences_info: dict[str, Any],
    duration_sec: float,
    min_speech_sec: float = 0.15,
) -> list[tuple[float, float]]:
    """Convert silence intervals into sorted active speech intervals (complement over [0, duration_sec])."""
    dur = max(0.0, float(duration_sec))
    if dur <= 0.0:
        return []
    raw_sil = sorted(
        (
            max(0.0, float(item["baslangic"])),
            min(dur, float(item["bitis"])),
        )
        for item in (silences_info.get("araliklar") or [])
        if float(item["bitis"]) > float(item["baslangic"])
    )
    active: list[tuple[float, float]] = []
    cursor = 0.0
    for s_b, s_e in raw_sil:
        if s_b > cursor and (s_b - cursor) >= min_speech_sec:
            active.append((round(cursor, 3), round(s_b, 3)))
        cursor = max(cursor, s_e)
    if dur > cursor and (dur - cursor) >= min_speech_sec:
        active.append((round(cursor, 3), round(dur, 3)))
    return active


def merge_speech_activity_union(
    silences_primary: dict[str, Any],
    silences_secondary: dict[str, Any],
    duration_sec: float,
    min_silence_sec: float = 0.30,
) -> dict[str, Any]:
    """Compute OR/union of two independently thresholded speech channels (e.g. Mic + Discord)."""
    dur = max(0.0, float(duration_sec))
    combined = silences_to_speech_intervals(silences_primary, dur) + silences_to_speech_intervals(
        silences_secondary, dur
    )
    combined.sort(key=lambda pair: pair[0])

    merged_active: list[tuple[float, float]] = []
    for b, e in combined:
        if not merged_active or b > merged_active[-1][1]:
            merged_active.append((b, e))
        else:
            merged_active[-1] = (merged_active[-1][0], max(merged_active[-1][1], e))

    union_silences: list[dict[str, float]] = []
    total_sil_sec = 0.0
    cursor = 0.0
    for a_b, a_e in merged_active:
        if (a_b - cursor) >= min_silence_sec:
            s_sec = round(cursor, 3)
            e_sec = round(a_b, 3)
            d_sec = round(e_sec - s_sec, 3)
            total_sil_sec += d_sec
            union_silences.append({"baslangic": s_sec, "bitis": e_sec, "sure": d_sec})
        cursor = max(cursor, a_e)
    if (dur - cursor) >= min_silence_sec:
        s_sec = round(cursor, 3)
        e_sec = round(dur, 3)
        d_sec = round(e_sec - s_sec, 3)
        total_sil_sec += d_sec
        union_silences.append({"baslangic": s_sec, "bitis": e_sec, "sure": d_sec})

    return {
        "min_sessizlik_sn": min_silence_sec,
        "kullanilan_esik_dbfs": silences_primary.get("kullanilan_esik_dbfs", -45.0),
        "ikincil_esik_dbfs": silences_secondary.get("kullanilan_esik_dbfs", -45.0),
        "toplam_sessizlik_sayisi": len(union_silences),
        "toplam_sessizlik_suresi_sn": round(total_sil_sec, 3),
        "araliklar": union_silences,
        "aktif_konusma_araliklari": [
            {"baslangic": b, "bitis": e, "sure": round(e - b, 3)}
            for b, e in merged_active
        ],
    }


ACTIVE_SIGNAL_FLOOR_DB: float = -75.0
ACTION_TRANSIENT_DELTA_DB: float = 9.0
ACTION_PROMINENCE_DB: float = 10.0


def analyze_action_peaks(
    audio_array: np.ndarray,
    sample_rate: int = 16000,
) -> dict[str, Any]:
    """Per-second RMS dBFS and 100ms sub-window peak energy analyzer for game/desktop audio.
    Uses channel-relative adaptive thresholds computed over active (> -75 dBFS) seconds so
    quiet game tracks and loud FPS tracks both trigger accurately while dead/flat tracks stay silent.
    """
    total_secs = int(math.ceil(len(audio_array) / float(sample_rate)))
    if total_secs == 0:
        return {"yuzdelikler": {}, "esikler": {}, "aksiyon_saniye_sayisi": 0, "saniye_bazli": []}

    rms_list: list[float] = []
    peak_list: list[float] = []
    sub_win = int(sample_rate * 0.1)

    for sec in range(total_secs):
        if sec % 60 == 0:
            check_cancelled("audio_analyze")
        seg = audio_array[sec * sample_rate : (sec + 1) * sample_rate]
        if seg.size == 0:
            rms_db = -90.0
            peak_db = -90.0
        else:
            rms_val = float(np.sqrt(np.mean(seg * seg)))
            rms_db = max(-90.0, 20.0 * math.log10(rms_val + 1e-9))

            n_sub = seg.size // sub_win
            if n_sub >= 1:
                sub_blocks = seg[: n_sub * sub_win].reshape((n_sub, sub_win))
                sub_rms = np.sqrt(np.mean(sub_blocks * sub_blocks, axis=1))
                peak_db = max(-90.0, float(20.0 * math.log10(float(np.max(sub_rms)) + 1e-9)))
            else:
                peak_db = rms_db

        rms_list.append(round(rms_db, 2))
        peak_list.append(round(peak_db, 2))

    rms_arr = np.array(rms_list, dtype=np.float32)
    peak_arr = np.array(peak_list, dtype=np.float32)

    percentiles = {
        "rms_dbfs": {f"p{p}": round(float(np.percentile(rms_arr, p)), 2) for p in (25, 50, 75, 90, 95, 98)},
        "peak_100ms_dbfs": {
            f"p{p}": round(float(np.percentile(peak_arr, p)), 2) for p in (25, 50, 75, 90, 95, 98)
        },
    }

    active_mask = peak_arr > ACTIVE_SIGNAL_FLOOR_DB
    if bool(np.any(active_mask)):
        act_peaks = peak_arr[active_mask]
        act_rms = rms_arr[active_mask]
        act_p50 = float(np.percentile(act_peaks, 50))
        act_p95 = float(np.percentile(act_peaks, 95))
        act_p98 = float(np.percentile(act_peaks, 98))
        act_r50 = float(np.percentile(act_rms, 50))
        act_r98 = float(np.percentile(act_rms, 98))

        peak_thresh = round(max(act_p98, act_p50 + ACTION_PROMINENCE_DB), 2)
        rms_thresh = round(max(act_r98, act_r50 + ACTION_PROMINENCE_DB), 2)
        transient_floor = round(max(act_p95, ACTIVE_SIGNAL_FLOOR_DB + 5.0), 2)
    else:
        peak_thresh = ACTIVE_SIGNAL_FLOOR_DB
        rms_thresh = ACTIVE_SIGNAL_FLOOR_DB
        transient_floor = ACTIVE_SIGNAL_FLOOR_DB

    per_second: list[dict[str, Any]] = []
    action_count = 0
    for sec, (r_db, p_db) in enumerate(zip(rms_list, peak_list)):
        lo = max(0, sec - 7)
        hi = min(total_secs, sec + 8)
        base_db = round(float(np.median(rms_arr[lo:hi])), 2)
        delta_db = round(float(p_db - base_db), 2)
        has_signal = p_db > ACTIVE_SIGNAL_FLOOR_DB
        is_transient = (
            has_signal
            and (delta_db >= ACTION_TRANSIENT_DELTA_DB)
            and (p_db >= transient_floor)
        )
        is_peak = has_signal and ((p_db >= peak_thresh) or (r_db >= rms_thresh) or is_transient)
        if is_peak:
            action_count += 1
        per_second.append(
            {
                "saniye": sec,
                "zaman_damgasi": _mm_ss_floor(sec),
                "rms_dbfs": r_db,
                "peak_100ms_dbfs": p_db,
                "local_baseline_db": base_db,
                "transient_delta_db": delta_db,
                "aksiyon_piki": bool(is_peak),
            }
        )

    return {
        "yuzdelikler": percentiles,
        "esikler": {
            "peak_100ms_dbfs": peak_thresh,
            "rms_dbfs": rms_thresh,
            "transient_peak_floor_dbfs": transient_floor,
            "active_signal_floor_dbfs": ACTIVE_SIGNAL_FLOOR_DB,
        },
        "aksiyon_saniye_sayisi": action_count,
        "saniye_bazli": per_second,
    }


def extract_thumbnail(
    video_path: Path,
    output_jpg: Path,
    duration_sec: float = 0.0,
) -> Path | None:
    """Extract a single preview thumbnail frame without copying or scanning the entire video."""
    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    output_jpg.parent.mkdir(parents=True, exist_ok=True)
    seek_sec = min(15.0, max(0.0, duration_sec * 0.1)) if duration_sec > 2.0 else 0.0
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-ss",
        f"{seek_sec:.2f}",
        "-i",
        str(video_path.resolve()),
        "-frames:v",
        "1",
        "-vf",
        "scale=320:-1",
        "-q:v",
        "4",
        str(output_jpg.resolve()),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        creationflags=SUBPROCESS_FLAGS,
    )
    if res.returncode == 0 and output_jpg.is_file():
        return output_jpg
    return None
