"""Shared multi-track WAV exporter and UTF-8 URL-encoding utilities for DaVinci & Premiere."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any
import urllib.parse
import xml.etree.ElementTree as ET

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path, get_unique_path
from core.audio_analyzer import probe_media, volumedetect_stream
from core.cancellation import (
    OperationCancelled,
    check_cancelled,
    get_active_controller,
    wait_proc_cancellable,
)
from core.media_info import parse_rational_fps


def path_to_fcpxml_uri(path: Path) -> str:
    """UTF-8 percent-encoded RFC 8089 file URI for DaVinci Resolve FCPXML v1.9.
    Supports Turkish, Cyrillic, Chinese, spaces, and special characters on Windows & POSIX.
    """
    resolved = path.resolve() if hasattr(path, "resolve") else path
    posix = resolved.as_posix()
    if len(posix) >= 2 and posix[1] == ":" and posix[0].isalpha():
        drive = posix[0]
        rest = posix[2:].lstrip("/")
        encoded_rest = urllib.parse.quote(rest, safe="/", encoding="utf-8").lstrip("/")
        return f"file:///{drive}:/{encoded_rest}"
    encoded = urllib.parse.quote(posix.lstrip("/"), safe="/", encoding="utf-8").lstrip("/")
    return f"file:///{encoded}"


def path_to_premiere_uri(path: Path) -> str:
    """UTF-8 percent-encoded Adobe Premiere Pro XMEML v5 file URI (Windows & POSIX).
    Supports Turkish, Cyrillic, Chinese, spaces, and special characters without double slashes.
    """
    resolved = path.resolve() if hasattr(path, "resolve") else path
    posix = resolved.as_posix()
    if len(posix) >= 2 and posix[1] == ":" and posix[0].isalpha():
        drive = posix[0]
        rest = posix[2:].lstrip("/")
        encoded_rest = urllib.parse.quote(rest, safe="/", encoding="utf-8").lstrip("/")
        return f"file://localhost/{drive}%3a/{encoded_rest}"
    encoded = urllib.parse.quote(posix.lstrip("/"), safe="/", encoding="utf-8").lstrip("/")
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
    trim_start_sec: float | None = None,
    filename_prefix: str | None = None,
) -> list[dict[str, Any]]:
    """Export each active auxiliary audio stream as a frame-accurate 48kHz PCM WAV.
    When `trim_start_sec` is set (e.g. Shorts NLE XML), extracts only `[trim_start_sec, trim_start_sec + exact_duration_sec]`.
    """
    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    output_dir.mkdir(parents=True, exist_ok=True)
    ctrl = get_active_controller()
    wav_stem = (filename_prefix or "").strip() or video_path.stem
    eff_trim_start = max(0.0, float(trim_start_sec)) if trim_start_sec is not None else None

    exported: list[dict[str, Any]] = []
    for i, track in enumerate(aux_tracks):
        check_cancelled("export_wav", ctrl)
        wav_name = f"{wav_stem}_track{track['kanal_no']}_{track['rol_dosya']}.wav"
        wav_path = (output_dir / wav_name).resolve()

        if not (reuse_wav and wav_path.is_file() and wav_path.stat().st_size > 1024):
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
            ]
            if eff_trim_start is not None:
                cmd.extend(["-ss", f"{eff_trim_start:.6f}"])
            cmd.extend(
                [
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
            )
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


# ---------------------------------------------------------------------------
# Multi-Clip -> Single Unified Timeline Exporters (DaVinci FCPXML & Premiere)
# ---------------------------------------------------------------------------


@dataclass
class MultiClipTimelineEntry:
    """Per-source-clip input descriptor for unified multi-asset timeline export."""

    video_path: Path
    segments: list[dict[str, Any] | tuple[float, float]] = field(default_factory=list)
    width: int | None = None
    height: int | None = None
    fps: float | int | str | tuple[int, int] | Fraction | None = None
    fps_num: int | None = None
    fps_den: int | None = None
    duration_sec: float | None = None
    audio_track_count: int | None = None
    audio_channels: int = 2
    audio_rate: int = 48000
    audio_info: dict[str, Any] = field(default_factory=dict)
    aux_wavs: list[dict[str, Any]] | None = None


def _derive_multiclip_xmeml_rate(fps_num: int, fps_den: int) -> tuple[int, bool]:
    fps_float = fps_num / max(1, fps_den)
    nominal = round(fps_float * 1001.0 / 1000.0)
    if fps_den == 1001 or (
        abs(fps_float - (nominal * 1000.0 / 1001.0)) < 0.015
        and abs(fps_float - round(fps_float)) > 0.005
    ):
        return max(1, int(nominal)), True
    return max(1, int(round(fps_float))), False


def _fcpxml_rational(frames: int, fps_num: int, fps_den: int) -> str:
    if frames <= 0:
        return "0s"
    return f"{frames * fps_den}/{fps_num}s"


def _normalize_entry_segments(raw_segments: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in raw_segments or []:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            s_sec = float(item[0])
            e_sec = float(item[1])
            if e_sec > s_sec:
                normalized.append(
                    {
                        "start_sec": s_sec,
                        "end_sec": e_sec,
                        "etiket": "Anlatim",
                        "sebep": "",
                        "disabled": False,
                        "drop_reason": "",
                    }
                )
        elif isinstance(item, dict):
            s_sec = float(item.get("start_sec", item.get("start", 0.0)))
            e_sec = float(item.get("end_sec", item.get("end", 0.0)))
            if e_sec > s_sec:
                normalized.append(
                    {
                        "start_sec": s_sec,
                        "end_sec": e_sec,
                        "etiket": str(item.get("etiket") or item.get("label") or "Anlatim"),
                        "sebep": str(item.get("sebep") or item.get("reason") or ""),
                        "disabled": bool(item.get("disabled", False)),
                        "drop_reason": str(item.get("drop_reason") or "").strip(),
                    }
                )
    return normalized


def _resolve_multiclip_sources(
    clip_entries: list[MultiClipTimelineEntry | dict[str, Any]],
    output_dir: Path,
    include_mix: bool = False,
    reuse_wav: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Normalize ordered clip entries and deduplicate underlying source media assets by path."""
    resolved_entries: list[dict[str, Any]] = []
    sources_by_key: dict[str, dict[str, Any]] = {}

    for raw_entry in clip_entries:
        check_cancelled("export_multiclip")
        if isinstance(raw_entry, MultiClipTimelineEntry):
            v_path = Path(raw_entry.video_path).resolve()
            segs = _normalize_entry_segments(raw_entry.segments)
            e_width = raw_entry.width
            e_height = raw_entry.height
            e_fps = raw_entry.fps
            e_fps_num = raw_entry.fps_num
            e_fps_den = raw_entry.fps_den
            e_dur = raw_entry.duration_sec
            e_atracks = raw_entry.audio_track_count
            e_achans = raw_entry.audio_channels
            e_arate = raw_entry.audio_rate
            e_ainfo = dict(raw_entry.audio_info or {})
            e_aux = raw_entry.aux_wavs
        elif isinstance(raw_entry, dict):
            raw_p = (
                raw_entry.get("video_path")
                or raw_entry.get("path")
                or raw_entry.get("video_yolu")
            )
            if not raw_p:
                raise ValueError("Each clip_entry must specify 'video_path'.")
            v_path = Path(raw_p).resolve()
            raw_segs = (
                raw_entry.get("segments")
                if raw_entry.get("segments") is not None
                else (raw_entry.get("clips") or raw_entry.get("klipler") or [])
            )
            segs = _normalize_entry_segments(raw_segs)
            e_width = raw_entry.get("width")
            e_height = raw_entry.get("height")
            e_fps = raw_entry.get("fps")
            e_fps_num = raw_entry.get("fps_num")
            e_fps_den = raw_entry.get("fps_den")
            e_dur = raw_entry.get("duration_sec")
            e_atracks = raw_entry.get("audio_track_count")
            e_achans = int(raw_entry.get("audio_channels") or 2)
            e_arate = int(raw_entry.get("audio_rate") or 48000)
            e_ainfo = dict(raw_entry.get("audio_info") or raw_entry.get("ses_kanallari") or {})
            e_aux = raw_entry.get("aux_wavs")
        else:
            raise TypeError(f"Unsupported clip_entry type: {type(raw_entry)!r}")

        src_key = str(v_path)
        max_seg_end = max((s["end_sec"] for s in segs), default=0.0)

        if src_key not in sources_by_key:
            need_probe = (
                e_width is None
                or e_height is None
                or (e_fps is None and (e_fps_num is None or e_fps_den is None))
                or e_dur is None
                or e_atracks is None
            )
            probed_media: dict[str, Any] | None = None
            if need_probe and v_path.is_file():
                try:
                    probed_media = probe_timeline_media(v_path)
                except Exception:
                    probed_media = None

            if e_fps_num is not None and e_fps_den is not None and int(e_fps_den) > 0:
                s_num, s_den = int(e_fps_num), int(e_fps_den)
                s_fps = s_num / s_den
            elif e_fps is not None:
                s_num, s_den, s_fps = parse_rational_fps(e_fps)
            elif probed_media is not None:
                s_num = int(probed_media["fps_num"])
                s_den = int(probed_media["fps_den"])
                s_fps = float(probed_media["fps_float"])
            else:
                s_num, s_den, s_fps = 60, 1, 60.0

            s_w = int(e_width or (probed_media["width"] if probed_media else 1920))
            s_h = int(e_height or (probed_media["height"] if probed_media else 1080))

            if e_dur is not None and float(e_dur) > 0.0:
                s_dur = max(float(e_dur), max_seg_end)
            elif probed_media is not None and float(probed_media["duration_sec"]) > 0.0:
                s_dur = max(float(probed_media["duration_sec"]), max_seg_end)
            else:
                s_dur = max(1.0, max_seg_end)

            if e_atracks is not None:
                s_atracks = max(0, int(e_atracks))
            elif probed_media is not None:
                s_atracks = len(probed_media.get("ses_kanallari") or [])
            else:
                s_atracks = 1

            s_achans = int(
                probed_media["audio_channels"]
                if (probed_media and e_atracks is None)
                else e_achans
            )
            s_arate = int(
                probed_media["audio_rate"]
                if (probed_media and e_atracks is None)
                else e_arate
            )
            s_total_frames = max(1, int(round(s_dur * (s_num / max(1, s_den)))))

            exported_aux: list[dict[str, Any]] = []
            if e_aux is not None:
                exported_aux = list(e_aux)
            elif s_atracks >= 2 and v_path.is_file():
                if probed_media is None:
                    try:
                        probed_media = probe_timeline_media(v_path)
                    except Exception:
                        probed_media = None
                if probed_media is not None and len(probed_media.get("ses_kanallari") or []) >= 2:
                    aux_tracks = detect_auxiliary_audio_tracks(
                        video_path=v_path,
                        audio_streams=probed_media["ses_kanallari"],
                        plan_audio_info=e_ainfo,
                        include_mix=include_mix,
                    )
                    if aux_tracks:
                        exported_aux = export_auxiliary_wavs(
                            video_path=v_path,
                            aux_tracks=aux_tracks,
                            output_dir=output_dir,
                            exact_duration_sec=s_total_frames / (s_num / max(1, s_den)),
                            reuse_wav=reuse_wav,
                        )

            src_idx = len(sources_by_key) + 1
            for aux_i, aux_item in enumerate(exported_aux, start=1):
                aux_item = dict(aux_item)
                aux_item["asset_id"] = f"r_aux_{src_idx}_{aux_i}"
                aux_item["file_id"] = f"file-aux-{src_idx}-{aux_i}"
                aux_item["master_id"] = f"masterclip-aux-{src_idx}-{aux_i}"
                aux_item["lane"] = -aux_i
                if "fcpxml_uri" not in aux_item and "wav_path" in aux_item:
                    aux_item["fcpxml_uri"] = path_to_fcpxml_uri(Path(aux_item["wav_path"]))
                if "premiere_uri" not in aux_item and "wav_path" in aux_item:
                    aux_item["premiere_uri"] = path_to_premiere_uri(Path(aux_item["wav_path"]))
                exported_aux[aux_i - 1] = aux_item

            sources_by_key[src_key] = {
                "src_idx": src_idx,
                "path": v_path,
                "fcpxml_uri": path_to_fcpxml_uri(v_path),
                "premiere_uri": path_to_premiere_uri(v_path),
                "format_id": f"r_fmt_{src_idx}",
                "asset_id": f"r_vid_{src_idx}",
                "file_id": f"file-video-{src_idx}",
                "master_id": f"masterclip-video-{src_idx}",
                "width": s_w,
                "height": s_h,
                "fps_num": s_num,
                "fps_den": s_den,
                "fps_float": s_num / max(1, s_den),
                "total_frames": s_total_frames,
                "duration_sec": s_dur,
                "audio_track_count": s_atracks,
                "audio_channels": s_achans,
                "audio_rate": s_arate,
                "audio_info": e_ainfo,
                "aux_wavs": exported_aux,
            }
        else:
            existing = sources_by_key[src_key]
            if max_seg_end > existing["duration_sec"]:
                existing["duration_sec"] = max_seg_end
                existing["total_frames"] = max(
                    existing["total_frames"],
                    int(round(max_seg_end * existing["fps_float"])) + 1,
                )

        resolved_entries.append({"src_key": src_key, "segments": segs})

    return resolved_entries, sources_by_key


def export_multiclip_davinci_fcpxml(
    clip_entries: list[MultiClipTimelineEntry | dict[str, Any]],
    output_fcpxml_path: Path,
    timeline_width: int = 1920,
    timeline_height: int = 1080,
    timeline_fps: float | int | str | tuple[int, int] | Fraction = 60.0,
    project_name: str = "KlipTakt Multi-Clip Vlog",
    include_mix: bool = False,
    reuse_wav: bool = True,
    protect_overwrite: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Export multiple heterogeneous source clips onto a single contiguous DaVinci Resolve FCPXML v1.9 spine."""
    target_path = Path(output_fcpxml_path).resolve()
    if protect_overwrite:
        target_path = get_unique_path(target_path)
    output_dir = target_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    seq_num, seq_den, _ = parse_rational_fps(timeline_fps)
    seq_fps_float = seq_num / max(1, seq_den)
    seq_frame_dur = f"{seq_den}/{seq_num}s"
    seq_fps_int = int(round(seq_fps_float))

    resolved_entries, sources_by_key = _resolve_multiclip_sources(
        clip_entries=clip_entries,
        output_dir=output_dir,
        include_mix=include_mix,
        reuse_wav=reuse_wav,
    )

    fcpxml = ET.Element("fcpxml", {"version": "1.9"})
    resources = ET.SubElement(fcpxml, "resources")

    ET.SubElement(
        resources,
        "format",
        {
            "id": "r_seq",
            "name": f"FFVideoFormat{int(timeline_height)}p{seq_fps_int}",
            "frameDuration": seq_frame_dur,
            "width": str(int(timeline_width)),
            "height": str(int(timeline_height)),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    for src in sources_by_key.values():
        src_fps_int = int(round(src["fps_float"]))
        src_frame_dur = f"{src['fps_den']}/{src['fps_num']}s"
        # Ensure asset duration covers any cross-rate rounding at clip tail
        safe_src_frames = src["total_frames"] + max(2, int(round(src["fps_float"])))
        src_asset_dur = _fcpxml_rational(safe_src_frames, src["fps_num"], src["fps_den"])

        ET.SubElement(
            resources,
            "format",
            {
                "id": src["format_id"],
                "name": f"FFVideoFormat{src['height']}p{src_fps_int}",
                "frameDuration": src_frame_dur,
                "width": str(src["width"]),
                "height": str(src["height"]),
                "colorSpace": "1-1-1 (Rec. 709)",
            },
        )

        has_audio = src["audio_track_count"] >= 1
        asset_attrs: dict[str, str] = {
            "id": src["asset_id"],
            "name": src["path"].name,
            "start": "0s",
            "duration": src_asset_dur,
            "hasVideo": "1",
            "format": src["format_id"],
            "hasAudio": "1" if has_audio else "0",
        }
        if has_audio:
            asset_attrs["audioSources"] = str(max(1, src["audio_track_count"]))
            asset_attrs["audioChannels"] = str(src["audio_channels"])
            asset_attrs["audioRate"] = str(src["audio_rate"])

        vid_asset = ET.SubElement(resources, "asset", asset_attrs)
        ET.SubElement(vid_asset, "media-rep", {"kind": "original-media", "src": src["fcpxml_uri"]})

        for aux in src["aux_wavs"]:
            wav_p = Path(aux["wav_path"])
            aux_asset = ET.SubElement(
                resources,
                "asset",
                {
                    "id": aux["asset_id"],
                    "name": wav_p.name,
                    "start": "0s",
                    "duration": src_asset_dur,
                    "hasVideo": "0",
                    "hasAudio": "1",
                    "audioSources": "1",
                    "audioChannels": str(aux.get("channels", 1)),
                    "audioRate": str(aux.get("sample_rate", 48000)),
                },
            )
            ET.SubElement(
                aux_asset, "media-rep", {"kind": "original-media", "src": aux["fcpxml_uri"]}
            )

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", {"name": "KlipTakt Multi-Clip"})
    project = ET.SubElement(event, "project", {"name": project_name})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r_seq",
            "duration": "0s",
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ET.SubElement(sequence, "spine")

    offset_seq_frames = 0
    added_segments = 0
    connected_audio_clips = 0

    for entry in resolved_entries:
        src = sources_by_key[entry["src_key"]]
        src_num = src["fps_num"]
        src_den = src["fps_den"]
        src_fps_f = src["fps_float"]

        for seg in entry["segments"]:
            dur_seq_frames = int(round((seg["end_sec"] - seg["start_sec"]) * seq_fps_float))
            if dur_seq_frames <= 0:
                continue

            added_segments += 1
            start_src_frames = max(0, int(round(seg["start_sec"] * src_fps_f)))
            offset_str = _fcpxml_rational(offset_seq_frames, seq_num, seq_den)
            dur_str = _fcpxml_rational(dur_seq_frames, seq_num, seq_den)
            start_str = _fcpxml_rational(start_src_frames, src_num, src_den)

            label = seg["etiket"]
            reason = seg["sebep"]
            is_disabled = seg["disabled"]

            clip_attrs: dict[str, str] = {
                "ref": src["asset_id"],
                "offset": offset_str,
                "name": f"{src['path'].stem} #{added_segments:03d} [{label}]",
                "start": start_str,
                "duration": dur_str,
                "format": src["format_id"],
                "tcFormat": "NDF",
            }
            if is_disabled:
                clip_attrs["enabled"] = "0"

            ac = ET.SubElement(spine, "asset-clip", clip_attrs)

            # Connected auxiliary audio WAVs precede <marker> with exact FCPXML v1.9 sync
            for aux in src["aux_wavs"]:
                aux_attrs: dict[str, str] = {
                    "ref": aux["asset_id"],
                    "lane": str(aux["lane"]),
                    "offset": start_str,
                    "name": f"{src['path'].stem} #{added_segments:03d} [{aux.get('etiket_adi', 'Aux')}]",
                    "start": start_str,
                    "duration": dur_str,
                    "audioRole": str(aux.get("audio_role", "dialogue")),
                }
                if is_disabled:
                    aux_attrs["enabled"] = "0"
                ET.SubElement(ac, "asset-clip", aux_attrs)
                connected_audio_clips += 1

            short_reason = " ".join(reason.split())
            if len(short_reason) > 58:
                short_reason = short_reason[:55].rstrip() + "..."
            mk_val = f"[{label}] {short_reason}".strip()
            mk_attrs: dict[str, str] = {
                "start": start_str,
                "duration": seq_frame_dur,
                "value": mk_val,
                "note": reason,
            }
            if is_disabled:
                mk_attrs["completed"] = "0"
            ET.SubElement(ac, "marker", mk_attrs)

            offset_seq_frames += dur_seq_frames

    sequence.set("duration", _fcpxml_rational(offset_seq_frames, seq_num, seq_den))

    ET.indent(fcpxml, space="  ")
    xml_body = ET.tostring(fcpxml, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n"
    target_path.write_text(full_xml, encoding="utf-8")

    return target_path, {
        "format": "fcpxml",
        "path": str(target_path),
        "asset_count": len(sources_by_key),
        "clip_count": added_segments,
        "connected_audio_clips": connected_audio_clips,
        "total_frames": offset_seq_frames,
        "total_duration_sec": round(offset_seq_frames / seq_fps_float, 3),
        "fps": f"{seq_num}/{seq_den}",
    }


def export_multiclip_premiere_xml(
    clip_entries: list[MultiClipTimelineEntry | dict[str, Any]],
    output_xml_path: Path,
    timeline_width: int = 1920,
    timeline_height: int = 1080,
    timeline_fps: float | int | str | tuple[int, int] | Fraction = 60.0,
    project_name: str = "KlipTakt Multi-Clip Vlog",
    include_mix: bool = False,
    reuse_wav: bool = True,
    protect_overwrite: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Export multiple heterogeneous source clips onto a single contiguous Adobe Premiere Pro XMEML v5 sequence."""
    target_path = Path(output_xml_path).resolve()
    if protect_overwrite:
        target_path = get_unique_path(target_path)
    output_dir = target_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    seq_num, seq_den, _ = parse_rational_fps(timeline_fps)
    seq_fps_float = seq_num / max(1, seq_den)
    seq_tb, seq_ntsc = _derive_multiclip_xmeml_rate(seq_num, seq_den)

    resolved_entries, sources_by_key = _resolve_multiclip_sources(
        clip_entries=clip_entries,
        output_dir=output_dir,
        include_mix=include_mix,
        reuse_wav=reuse_wav,
    )

    def _add_rate(parent: ET.Element, tb: int, ntsc: bool) -> None:
        r_el = ET.SubElement(parent, "rate")
        ET.SubElement(r_el, "timebase").text = str(tb)
        ET.SubElement(r_el, "ntsc").text = "TRUE" if ntsc else "FALSE"

    def _add_tc(parent: ET.Element, tb: int, ntsc: bool) -> None:
        tc = ET.SubElement(parent, "timecode")
        _add_rate(tc, tb, ntsc)
        ET.SubElement(tc, "string").text = "00:00:00:00"
        ET.SubElement(tc, "frame").text = "0"
        ET.SubElement(tc, "displayformat").text = "NDF"

    # Flatten contiguous timeline segments in sequence-frame grid
    placed_segments: list[dict[str, Any]] = []
    timeline_cursor = 0
    max_aux_tracks = 0

    for entry in resolved_entries:
        src = sources_by_key[entry["src_key"]]
        max_aux_tracks = max(max_aux_tracks, len(src["aux_wavs"]))
        for seg in entry["segments"]:
            dur_seq_frames = int(round((seg["end_sec"] - seg["start_sec"]) * seq_fps_float))
            if dur_seq_frames <= 0:
                continue
            in_seq_frames = max(0, int(round(seg["start_sec"] * seq_fps_float)))
            out_seq_frames = in_seq_frames + dur_seq_frames
            idx = len(placed_segments) + 1
            placed_segments.append(
                {
                    "idx": idx,
                    "src": src,
                    "start": timeline_cursor,
                    "end": timeline_cursor + dur_seq_frames,
                    "in": in_seq_frames,
                    "out": out_seq_frames,
                    "label": seg["etiket"],
                    "reason": seg["sebep"],
                    "disabled": seg["disabled"],
                }
            )
            timeline_cursor += dur_seq_frames

    xmeml = ET.Element("xmeml", {"version": "5"})
    sequence = ET.SubElement(xmeml, "sequence", {"id": "sequence-kliptakt-multiclip-1"})
    ET.SubElement(sequence, "name").text = project_name
    ET.SubElement(sequence, "duration").text = str(timeline_cursor)
    _add_rate(sequence, seq_tb, seq_ntsc)
    _add_tc(sequence, seq_tb, seq_ntsc)

    seq_media = ET.SubElement(sequence, "media")
    video_sec = ET.SubElement(seq_media, "video")
    v_fmt = ET.SubElement(video_sec, "format")
    v_sc = ET.SubElement(v_fmt, "samplecharacteristics")
    _add_rate(v_sc, seq_tb, seq_ntsc)
    ET.SubElement(v_sc, "width").text = str(int(timeline_width))
    ET.SubElement(v_sc, "height").text = str(int(timeline_height))
    ET.SubElement(v_sc, "anamorphic").text = "FALSE"
    ET.SubElement(v_sc, "pixelaspectratio").text = "square"
    ET.SubElement(v_sc, "fielddominance").text = "none"

    v1_track = ET.SubElement(video_sec, "track")
    ET.SubElement(v1_track, "enabled").text = "TRUE"
    ET.SubElement(v1_track, "locked").text = "FALSE"

    defined_file_ids: set[str] = set()

    def _attach_src_video_file(parent_ci: ET.Element, src: dict[str, Any]) -> None:
        fid = src["file_id"]
        if fid in defined_file_ids:
            ET.SubElement(parent_ci, "file", {"id": fid})
            return
        defined_file_ids.add(fid)
        src_tb, src_ntsc = _derive_multiclip_xmeml_rate(src["fps_num"], src["fps_den"])
        f_el = ET.SubElement(parent_ci, "file", {"id": fid})
        ET.SubElement(f_el, "name").text = src["path"].name
        ET.SubElement(f_el, "pathurl").text = src["premiere_uri"]
        _add_rate(f_el, src_tb, src_ntsc)
        ET.SubElement(f_el, "duration").text = str(src["total_frames"])
        _add_tc(f_el, src_tb, src_ntsc)
        f_media = ET.SubElement(f_el, "media")
        fv = ET.SubElement(f_media, "video")
        fv_sc = ET.SubElement(fv, "samplecharacteristics")
        _add_rate(fv_sc, src_tb, src_ntsc)
        ET.SubElement(fv_sc, "width").text = str(src["width"])
        ET.SubElement(fv_sc, "height").text = str(src["height"])
        ET.SubElement(fv_sc, "anamorphic").text = "FALSE"
        ET.SubElement(fv_sc, "pixelaspectratio").text = "square"
        ET.SubElement(fv_sc, "fielddominance").text = "none"
        if src["audio_track_count"] >= 1:
            fa = ET.SubElement(f_media, "audio")
            fa_sc = ET.SubElement(fa, "samplecharacteristics")
            ET.SubElement(fa_sc, "depth").text = "16"
            ET.SubElement(fa_sc, "samplerate").text = str(src["audio_rate"])
            ET.SubElement(fa, "channelcount").text = str(src["audio_channels"])

    # Pre-index per-track clipindex (1-based within each audio track) for exact Premiere <link> parity
    a1_clip_indices: dict[int, int] = {}
    a1_counter = 0
    aux_clip_indices: list[dict[int, int]] = [{} for _ in range(max_aux_tracks)]
    aux_counters = [0] * max_aux_tracks

    for seg_item in placed_segments:
        idx = seg_item["idx"]
        src = seg_item["src"]
        if src["audio_track_count"] >= 1:
            a1_counter += 1
            a1_clip_indices[idx] = a1_counter
        for aux_pos in range(len(src["aux_wavs"])):
            aux_counters[aux_pos] += 1
            aux_clip_indices[aux_pos][idx] = aux_counters[aux_pos]

    def _attach_links(parent_ci: ET.Element, seg_item: dict[str, Any]) -> None:
        idx = seg_item["idx"]
        src = seg_item["src"]
        if idx not in a1_clip_indices and not src["aux_wavs"]:
            return
        lv = ET.SubElement(parent_ci, "link")
        ET.SubElement(lv, "linkclipref").text = f"clipitem-v1-{idx}"
        ET.SubElement(lv, "mediatype").text = "video"
        ET.SubElement(lv, "trackindex").text = "1"
        ET.SubElement(lv, "clipindex").text = str(idx)

        if idx in a1_clip_indices:
            la1 = ET.SubElement(parent_ci, "link")
            ET.SubElement(la1, "linkclipref").text = f"clipitem-a1-{idx}"
            ET.SubElement(la1, "mediatype").text = "audio"
            ET.SubElement(la1, "trackindex").text = "1"
            ET.SubElement(la1, "clipindex").text = str(a1_clip_indices[idx])
            ET.SubElement(la1, "groupindex").text = "1"

        for aux_pos in range(len(src["aux_wavs"])):
            track_num = aux_pos + 2
            lax = ET.SubElement(parent_ci, "link")
            ET.SubElement(lax, "linkclipref").text = f"clipitem-a{track_num}-{idx}"
            ET.SubElement(lax, "mediatype").text = "audio"
            ET.SubElement(lax, "trackindex").text = str(track_num)
            ET.SubElement(lax, "clipindex").text = str(aux_clip_indices[aux_pos][idx])
            ET.SubElement(lax, "groupindex").text = "1"

    for seg_item in placed_segments:
        idx = seg_item["idx"]
        src = seg_item["src"]
        seq_scaled_total = max(
            seg_item["out"], int(round(src["duration_sec"] * seq_fps_float))
        )
        ci = ET.SubElement(v1_track, "clipitem", {"id": f"clipitem-v1-{idx}"})
        ET.SubElement(ci, "masterclipid").text = src["master_id"]
        ET.SubElement(ci, "name").text = f"{src['path'].stem} #{idx:03d} [{seg_item['label']}]"
        ET.SubElement(ci, "enabled").text = "FALSE" if seg_item["disabled"] else "TRUE"
        ET.SubElement(ci, "duration").text = str(seq_scaled_total)
        _add_rate(ci, seq_tb, seq_ntsc)
        ET.SubElement(ci, "start").text = str(seg_item["start"])
        ET.SubElement(ci, "end").text = str(seg_item["end"])
        ET.SubElement(ci, "in").text = str(seg_item["in"])
        ET.SubElement(ci, "out").text = str(seg_item["out"])
        _attach_src_video_file(ci, src)

        mk = ET.SubElement(ci, "marker")
        ET.SubElement(mk, "comment").text = seg_item["reason"]
        ET.SubElement(mk, "name").text = f"[{seg_item['label']}] {seg_item['reason'][:55]}".strip()
        ET.SubElement(mk, "in").text = str(seg_item["in"])
        ET.SubElement(mk, "out").text = "-1"

        _attach_links(ci, seg_item)

    # Audio section: A1 primary embedded audio + A2..An per-clip auxiliary WAVs
    audio_sec = ET.SubElement(seq_media, "audio")
    ET.SubElement(audio_sec, "numOutputChannels").text = "2"
    a_fmt = ET.SubElement(audio_sec, "format")
    a_sc = ET.SubElement(a_fmt, "samplecharacteristics")
    ET.SubElement(a_sc, "depth").text = "16"
    ET.SubElement(a_sc, "samplerate").text = "48000"

    a1_track = ET.SubElement(
        audio_sec,
        "track",
        {"MZ.TrackName": "Primary Audio", "premiereChannelType": "stereo"},
    )
    ET.SubElement(a1_track, "enabled").text = "TRUE"
    ET.SubElement(a1_track, "locked").text = "FALSE"

    for seg_item in placed_segments:
        idx = seg_item["idx"]
        src = seg_item["src"]
        if src["audio_track_count"] < 1:
            continue
        seq_scaled_total = max(
            seg_item["out"], int(round(src["duration_sec"] * seq_fps_float))
        )
        ci = ET.SubElement(
            a1_track,
            "clipitem",
            {"id": f"clipitem-a1-{idx}", "premiereChannelType": "stereo"},
        )
        ET.SubElement(ci, "masterclipid").text = src["master_id"]
        ET.SubElement(ci, "name").text = f"{src['path'].stem} #{idx:03d} [Audio 1]"
        ET.SubElement(ci, "enabled").text = "FALSE" if seg_item["disabled"] else "TRUE"
        ET.SubElement(ci, "duration").text = str(seq_scaled_total)
        _add_rate(ci, seq_tb, seq_ntsc)
        ET.SubElement(ci, "start").text = str(seg_item["start"])
        ET.SubElement(ci, "end").text = str(seg_item["end"])
        ET.SubElement(ci, "in").text = str(seg_item["in"])
        ET.SubElement(ci, "out").text = str(seg_item["out"])
        _attach_src_video_file(ci, src)

        st = ET.SubElement(ci, "sourcetrack")
        ET.SubElement(st, "mediatype").text = "audio"
        ET.SubElement(st, "trackindex").text = "1"

        _attach_links(ci, seg_item)

    for aux_pos in range(max_aux_tracks):
        track_num = aux_pos + 2
        ax_track = ET.SubElement(
            audio_sec,
            "track",
            {"MZ.TrackName": f"Aux Audio {aux_pos + 1}", "premiereChannelType": "stereo"},
        )
        ET.SubElement(ax_track, "enabled").text = "TRUE"
        ET.SubElement(ax_track, "locked").text = "FALSE"

        for seg_item in placed_segments:
            idx = seg_item["idx"]
            src = seg_item["src"]
            if aux_pos >= len(src["aux_wavs"]):
                continue
            aux = src["aux_wavs"][aux_pos]
            ch_type = "mono" if int(aux.get("channels", 1)) == 1 else "stereo"
            seq_scaled_total = max(
                seg_item["out"], int(round(src["duration_sec"] * seq_fps_float))
            )
            ci = ET.SubElement(
                ax_track,
                "clipitem",
                {"id": f"clipitem-a{track_num}-{idx}", "premiereChannelType": ch_type},
            )
            ET.SubElement(ci, "masterclipid").text = aux["master_id"]
            ET.SubElement(ci, "name").text = (
                f"{src['path'].stem} #{idx:03d} [{aux.get('etiket_adi', f'Aux {aux_pos + 1}')}]"
            )
            ET.SubElement(ci, "enabled").text = "FALSE" if seg_item["disabled"] else "TRUE"
            ET.SubElement(ci, "duration").text = str(seq_scaled_total)
            _add_rate(ci, seq_tb, seq_ntsc)
            ET.SubElement(ci, "start").text = str(seg_item["start"])
            ET.SubElement(ci, "end").text = str(seg_item["end"])
            ET.SubElement(ci, "in").text = str(seg_item["in"])
            ET.SubElement(ci, "out").text = str(seg_item["out"])

            aux_fid = aux["file_id"]
            if aux_fid not in defined_file_ids:
                defined_file_ids.add(aux_fid)
                wav_p = Path(aux["wav_path"])
                af_el = ET.SubElement(ci, "file", {"id": aux_fid})
                ET.SubElement(af_el, "name").text = wav_p.name
                ET.SubElement(af_el, "pathurl").text = aux["premiere_uri"]
                _add_rate(af_el, seq_tb, seq_ntsc)
                ET.SubElement(af_el, "duration").text = str(seq_scaled_total)
                _add_tc(af_el, seq_tb, seq_ntsc)
                af_media = ET.SubElement(af_el, "media")
                afa = ET.SubElement(af_media, "audio")
                afa_sc = ET.SubElement(afa, "samplecharacteristics")
                ET.SubElement(afa_sc, "depth").text = "16"
                ET.SubElement(afa_sc, "samplerate").text = str(aux.get("sample_rate", 48000))
                ET.SubElement(afa, "channelcount").text = str(aux.get("channels", 1))
            else:
                ET.SubElement(ci, "file", {"id": aux_fid})

            st = ET.SubElement(ci, "sourcetrack")
            ET.SubElement(st, "mediatype").text = "audio"
            ET.SubElement(st, "trackindex").text = "1"

            _attach_links(ci, seg_item)

    for seg_item in placed_segments:
        smk = ET.SubElement(sequence, "marker")
        ET.SubElement(smk, "comment").text = seg_item["reason"]
        ET.SubElement(smk, "name").text = (
            f"[{seg_item['label']}] {seg_item['reason'][:55]}".strip()
        )
        ET.SubElement(smk, "in").text = str(seg_item["start"])
        ET.SubElement(smk, "out").text = "-1"

    ET.indent(xmeml, space="  ")
    xml_body = ET.tostring(xmeml, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + xml_body + "\n"
    target_path.write_text(full_xml, encoding="utf-8")

    return target_path, {
        "format": "premiere_xml",
        "path": str(target_path),
        "asset_count": len(sources_by_key),
        "clip_count": len(placed_segments),
        "audio_tracks": 1 + max_aux_tracks,
        "timebase": seq_tb,
        "ntsc": seq_ntsc,
        "total_frames": timeline_cursor,
        "total_duration_sec": round(timeline_cursor / seq_fps_float, 3),
    }
