"""Shared multi-track WAV exporter and UTF-8 URL-encoding utilities for DaVinci & Premiere."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any
import urllib.parse

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.audio_analyzer import volumedetect_stream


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
    """Read exact rational FPS, frame count, and audio stream metadata via ffprobe."""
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
    data = json.loads(res.stdout)

    duration_sec = float(data.get("format", {}).get("duration", 0.0))
    width = 1920
    height = 1080
    fps_frac = Fraction(60, 1)
    nb_frames: int | None = None

    audio_streams: list[dict[str, Any]] = []
    audio_order = 0
    for s in data.get("streams", []):
        ctype = s.get("codec_type")
        if ctype == "video":
            width = int(s.get("width") or 1920)
            height = int(s.get("height") or 1080)
            rate_str = s.get("r_frame_rate") or s.get("avg_frame_rate") or "60/1"
            if "/" in str(rate_str):
                num_s, den_s = str(rate_str).split("/", 1)
                if int(den_s) > 0:
                    fps_frac = Fraction(int(num_s), int(den_s))
            else:
                fps_frac = Fraction(str(rate_str)).limit_denominator(10000)
            if s.get("nb_frames"):
                try:
                    nb_frames = int(s["nb_frames"])
                except (TypeError, ValueError):
                    pass
        elif ctype == "audio":
            br_raw = s.get("bit_rate")
            try:
                br = int(br_raw) if br_raw is not None else 0
            except (TypeError, ValueError):
                br = 0
            audio_streams.append(
                {
                    "akis_indeksi": audio_order,
                    "kanal_no": audio_order + 1,
                    "stream_index": s.get("index"),
                    "ad": (s.get("tags") or {}).get("name") or f"Track{audio_order + 1}",
                    "channels": int(s.get("channels") or 2),
                    "sample_rate": int(s.get("sample_rate") or 48000),
                    "bit_rate": br,
                }
            )
            audio_order += 1

    fps_float = float(fps_frac)
    if nb_frames is None or nb_frames <= 0:
        nb_frames = max(1, int(round(duration_sec * fps_float)))

    audio_sources = max(1, len(audio_streams))
    audio_channels = int(audio_streams[0]["channels"]) if audio_streams else 2
    audio_rate = int(audio_streams[0]["sample_rate"]) if audio_streams else 48000

    return {
        "width": width,
        "height": height,
        "fps_num": fps_frac.numerator,
        "fps_den": fps_frac.denominator,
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

    auto_mix_no: int | None = None
    if plan_mix_no is None and len(active_aux) >= 2:
        t1_mean, t1_max = volumedetect_stream(video_path, 0)
        other_maxes = [t1_max] if t1_max is not None else []
        other_maxes.extend(k["max_volume_db"] for k in active_aux if k["max_volume_db"] is not None)
        highest = max(
            active_aux,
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
        if not include_mix and mix_no is not None and kno == int(mix_no):
            continue

        if (plan_mic_no is not None and kno == int(plan_mic_no)) or (
            plan_mic_no is None and int(track["akis_indeksi"]) == 1
        ):
            role_file = "mikrofon"
            label_name = "Mikrofon"
            audio_role = "dialogue"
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

    exported: list[dict[str, Any]] = []
    for i, track in enumerate(aux_tracks):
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
            subprocess.run(cmd, check=True, creationflags=SUBPROCESS_FLAGS)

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
