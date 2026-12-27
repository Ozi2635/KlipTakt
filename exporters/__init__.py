"""Shared multi-track WAV exporter and UTF-8 URL-encoding utilities for DaVinci & Premiere."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any
import urllib.parse

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.audio_analyzer import probe_media, volumedetect_stream
from core.cancellation import (
    OperationCancelled,
    check_cancelled,
    get_active_controller,
    wait_proc_cancellable,
)


def path_to_fcpxml_uri(path: Path) -> str:
    """UTF-8 percent-encoded RFC 8089 file URI for DaVinci Resolve FCPXML v1.9.
    Supports Turkish, Cyrillic, Chinese, spaces, and special characters on Windows & POSIX.
    """
    resolved = path.resolve()
    posix = resolved.as_posix()
    if os.name == "nt" or (len(posix) >= 2 and posix[1] == ":"):
        drive = posix[0]
        rest = posix[2:].lstrip("/")
        encoded_rest = urllib.parse.quote(rest, safe="/", encoding="utf-8")
        return f"file:///{drive}:/{encoded_rest}"
    encoded = urllib.parse.quote(posix.lstrip("/"), safe="/", encoding="utf-8")
    return f"file:///{encoded}"


def path_to_premiere_uri(path: Path) -> str:
    """UTF-8 percent-encoded Adobe Premiere Pro XMEML v5 Windows URI (file://localhost/C%3a/...).
    Supports Turkish, Cyrillic, Chinese, spaces, and special characters.
    """
    resolved = path.resolve()
    posix = resolved.as_posix()
    if os.name == "nt" or (len(posix) >= 2 and posix[1] == ":"):
        drive = posix[0]
        rest = posix[2:].lstrip("/")
        encoded_rest = urllib.parse.quote(rest, safe="/", encoding="utf-8")
        return f"file://localhost/{drive}%3a/{encoded_rest}"
    encoded = urllib.parse.quote(posix.lstrip("/"), safe="/", encoding="utf-8")
    return f"file://localhost/{encoded}"


def probe_timeline_media(video_path: Path) -> dict[str, Any]:
    """Read exact rational FPS, frame count, and audio stream metadata via shared core.audio_analyzer.probe_media."""
    probed = probe_media(video_path)
    video_info = probed.get("video", {})
    raw_streams = probed.get("ses_akislari", [])

    fps_num = int(video_info.get("fps_num") or 60)
    fps_den = int(video_info.get("fps_den") or 1)
    fps_float = fps_num / max(1, fps_den)
    duration_sec = float(video_info.get("sure_sn") or 0.0)
    nb_frames = int(video_info.get("nb_frames") or 0)
    if nb_frames <= 0:
        nb_frames = max(1, int(round(duration_sec * fps_float)))

    audio_streams = [
        {
            "akis_indeksi": int(s["akis_indeksi"]),
            "kanal_no": int(s["kanal_no"]),
            "stream_index": s.get("stream_index"),
            "ad": s.get("ad") or f"Track{int(s['kanal_no'])}",
            "channels": int(s.get("channels") or 2),
            "sample_rate": int(s.get("sample_rate") or 48000),
            "bit_rate": int(s.get("bit_rate") or 0),
        }
        for s in raw_streams
    ]

    audio_sources = max(1, len(audio_streams))
    audio_channels = int(audio_streams[0]["channels"]) if audio_streams else 2
    audio_rate = int(audio_streams[0]["sample_rate"]) if audio_streams else 48000

    return {
        "width": int(video_info.get("genislik") or 1920),
        "height": int(video_info.get("yukseklik") or 1080),
        "fps_num": fps_num,
        "fps_den": fps_den,
        "fps_float": fps_float,
        "total_frames": nb_frames,
        "duration_sec": duration_sec if duration_sec > 0 else (nb_frames / fps_float),
        "audio_sources": audio_sources,
        "audio_channels": audio_channels,
        "audio_rate": audio_rate,
        "ses_kanallari": audio_streams,
    }


def _slug_label(text: str) -> str:
    clean = re.sub(r"[^\w-]+", "_", text.strip().lower(), flags=re.UNICODE).strip("_")
    return clean or "aux_audio"


def detect_auxiliary_audio_tracks(
    video_path: Path,
    audio_streams: list[dict[str, Any]],
    plan_audio_info: dict[str, Any],
    include_mix: bool = False,
) -> list[dict[str, Any]]:
    """Detect non-empty (> -80 dB), non-mix auxiliary audio tracks beyond 0:a:0 (e.g. Microphone Track 2)."""
    aux_candidates = [dict(k) for k in audio_streams if int(k["akis_indeksi"]) >= 1]
    if not aux_candidates:
        return []

    with ThreadPoolExecutor(max_workers=max(1, min(4, len(aux_candidates)))) as pool:
        measurements = list(
            pool.map(lambda k: volumedetect_stream(video_path, int(k["akis_indeksi"])), aux_candidates)
        )

    active_aux: list[dict[str, Any]] = []
    for track, (mean_v, max_v) in zip(aux_candidates, measurements):
        track["mean_volume_db"] = mean_v
        track["max_volume_db"] = max_v
        is_empty = (mean_v is None or mean_v <= -80.0) or (0 < int(track["bit_rate"]) < 5000)
        if not is_empty:
            active_aux.append(track)

    plan_mix_no = plan_audio_info.get("miks_kanal_no")
    plan_mic_no = plan_audio_info.get("mikrofon_kanal_no")
    plan_game_no = plan_audio_info.get("oyun_kanal_no")
    plan_sec_no = plan_audio_info.get("ikincil_konusma_kanal_no")
    if plan_sec_no is not None and int(plan_sec_no) in {
        int(n) for n in (plan_mic_no, plan_game_no) if n is not None
    }:
        plan_sec_no = None
    assigned_nos = {int(n) for n in (plan_mic_no, plan_game_no, plan_sec_no) if n is not None}

    auto_mix_no: int | None = None
    if plan_mix_no is None and plan_sec_no is None and len(active_aux) >= 2:
        t1_mean, t1_max = volumedetect_stream(video_path, 0)
        other_maxes = [t1_max] if t1_max is not None else []
        other_maxes.extend(k["max_volume_db"] for k in active_aux if k["max_volume_db"] is not None)
        unassigned_aux = [k for k in active_aux if int(k["kanal_no"]) not in assigned_nos]
        if unassigned_aux:
            highest = max(
                unassigned_aux,
                key=lambda k: k["mean_volume_db"] if k["mean_volume_db"] is not None else -999.0,
            )
            if highest["max_volume_db"] is not None:
                matching_peaks = sum(
                    1 for mv in other_maxes if abs(mv - highest["max_volume_db"]) <= 0.2
                )
                if matching_peaks >= 2 and (
                    t1_mean is None or (highest["mean_volume_db"] or -999.0) > t1_mean
                ):
                    auto_mix_no = int(highest["kanal_no"])

    mix_no = plan_mix_no if plan_mix_no is not None else auto_mix_no

    selected: list[dict[str, Any]] = []
    for track in active_aux:
        kno = int(track["kanal_no"])
        if not include_mix and mix_no is not None and kno == int(mix_no) and kno not in assigned_nos:
            continue

        if (plan_mic_no is not None and kno == int(plan_mic_no)) or (
            plan_mic_no is None and int(track["akis_indeksi"]) == 1
        ):
            role_file = "mikrofon"
            label_name = "Mikrofon"
            audio_role = "dialogue"
        elif plan_sec_no is not None and kno == int(plan_sec_no):
            role_file = "discord"
            label_name = "Discord"
            audio_role = "dialogue"
        elif plan_game_no is not None and kno == int(plan_game_no):
            role_file = "oyun"
            label_name = "Oyun"
            audio_role = "effects"
        elif mix_no is not None and kno == int(mix_no):
            role_file = "miks"
            label_name = "Miks"
            audio_role = "effects"
        else:
            custom = _slug_label(str(track["ad"]))
            if custom.startswith("track"):
                role_file = "ek_ses"
                label_name = f"Track{kno}"
            else:
                role_file = custom
                label_name = str(track["ad"])
            audio_role = "effects"

        track["rol_dosya"] = role_file
        track["etiket_adi"] = label_name
        track["audio_role"] = audio_role
        selected.append(track)

    return selected


def export_auxiliary_wavs(
    video_path: Path,
    aux_tracks: list[dict[str, Any]],
    output_dir: Path,
    exact_duration_sec: float,
    reuse_wav: bool = True,
) -> list[dict[str, Any]]:
    """Export each active auxiliary audio stream as a frame-accurate 48kHz PCM WAV matching video length."""
    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    output_dir.mkdir(parents=True, exist_ok=True)
    ctrl = get_active_controller()

    exported: list[dict[str, Any]] = []
    for i, track in enumerate(aux_tracks):
        check_cancelled("export_wav", ctrl)
        wav_name = f"{video_path.stem}_track{track['kanal_no']}_{track['rol_dosya']}.wav"
        wav_path = (output_dir / wav_name).resolve()

        if not (reuse_wav and wav_path.is_file() and wav_path.stat().st_size > 1024):
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path.resolve()),
                "-map",
                f"0:a:{track['akis_indeksi']}",
                "-vn",
                "-af",
                "apad",
                "-t",
                f"{exact_duration_sec:.6f}",
                "-c:a",
                "pcm_s16le",
                "-ar",
                "48000",
                "-ac",
                str(track["channels"]),
                str(wav_path),
            ]
            work_dir = Path(tempfile.mkdtemp(prefix="kliptakt_wav_"))
            err_log = work_dir / "ffmpeg_wav_err.log"
            if ctrl is not None:
                ctrl.register_temp_dir(str(work_dir))
                ctrl.register_in_progress_file(str(wav_path))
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
                        ret = wait_proc_cancellable(
                            proc,
                            stage="export_wav",
                            controller=ctrl,
                        )
                    except OperationCancelled:
                        raise
                    finally:
                        if ctrl is not None:
                            ctrl.unregister_proc(proc)
                if ret != 0:
                    err_tail = (
                        err_log.read_text(encoding="utf-8", errors="replace")[-1200:]
                        if err_log.is_file()
                        else ""
                    )
                    raise RuntimeError(
                        f"FFmpeg auxiliary WAV export failed (exit {ret}, {wav_name}):\n{err_tail}"
                    )
                if ctrl is not None:
                    ctrl.unregister_in_progress_file(str(wav_path))
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
                if ctrl is not None and not work_dir.exists():
                    ctrl.unregister_temp_dir(str(work_dir))

        exported.append(
            {
                "asset_id": f"r{3 + i}",
                "file_id": f"file-aux-{i + 1}",
                "lane": -(i + 1),
                "wav_path": wav_path,
                "fcpxml_uri": path_to_fcpxml_uri(wav_path),
                "premiere_uri": path_to_premiere_uri(wav_path),
                "channels": int(track["channels"]),
                "sample_rate": 48000,
                "kanal_no": int(track["kanal_no"]),
                "etiket_adi": str(track["etiket_adi"]),
                "audio_role": str(track["audio_role"]),
            }
        )
    return exported
