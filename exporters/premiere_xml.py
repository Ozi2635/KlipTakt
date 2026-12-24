"""Adobe Premiere Pro XMEML v5 (.xml) timeline exporter.
- Exact timebase & NTSC flag derived directly from ffprobe rational FPS
- UTF-8 percent-encoded Windows URIs (file://localhost/C%3a/...) supporting Turkish/Cyrillic/Chinese paths
- Separate synced 48kHz PCM WAV microphone track on A2
- V1 + A1 + A2 (+ extra active audio tracks) locked together via symmetric <link> blocks
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from exporters import (
    detect_auxiliary_audio_tracks,
    export_auxiliary_wavs,
    path_to_premiere_uri,
    probe_timeline_media,
)


def _derive_xmeml_rate(fps_num: int, fps_den: int) -> tuple[int, bool]:
    """Derive exact XMEML integer <timebase> and boolean <ntsc> from ffprobe rational frame rate."""
    fps_float = fps_num / max(1, fps_den)
    # Check 1001 denominator or classic NTSC fractional rates (23.976, 29.97, 47.952, 59.94, 119.88)
    nominal = round(fps_float * 1001.0 / 1000.0)
    if fps_den == 1001 or (
        abs(fps_float - (nominal * 1000.0 / 1001.0)) < 0.015 and abs(fps_float - round(fps_float)) > 0.005
    ):
        return max(1, int(nominal)), True
    return max(1, int(round(fps_float))), False


def _append_rate(parent: ET.Element, timebase: int, is_ntsc: bool) -> ET.Element:
    rate_el = ET.SubElement(parent, "rate")
    ET.SubElement(rate_el, "timebase").text = str(timebase)
    ET.SubElement(rate_el, "ntsc").text = "TRUE" if is_ntsc else "FALSE"
    return rate_el


def _append_timecode(parent: ET.Element, timebase: int, is_ntsc: bool) -> ET.Element:
    tc = ET.SubElement(parent, "timecode")
    _append_rate(tc, timebase, is_ntsc)
    ET.SubElement(tc, "string").text = "00:00:00:00"
    ET.SubElement(tc, "frame").text = "0"
    ET.SubElement(tc, "displayformat").text = "NDF"
    return tc


def _short_marker_name(label: str, reason: str, limit: int = 58) -> str:
    clean = " ".join(reason.split())
    if len(clean) > limit:
        clean = clean[: limit - 3].rstrip() + "..."
    return f"[{label}] {clean}"


def export_premiere_xml(
    plan_or_path: dict[str, Any] | Path,
    output_xml_path: Path,
    include_mix: bool = False,
    reuse_wav: bool = True,
    vertical_9x16: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Export rough cut or Shorts plan to Adobe Premiere Pro XMEML v5 (.xml) with V1+A1+A2 <link> locking."""
    if isinstance(plan_or_path, Path):
        plan = json.loads(plan_or_path.read_text(encoding="utf-8"))
    else:
        plan = plan_or_path

    video_path = Path(plan["video_yolu"]).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    output_xml_path = output_xml_path.resolve()
    output_dir = output_xml_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    media = probe_timeline_media(video_path)
    fps_num = int(media["fps_num"])
    fps_den = int(media["fps_den"])
    fps_float = float(media["fps_float"])
    total_frames = int(media["total_frames"])
    exact_duration_sec = total_frames / fps_float
    timebase, is_ntsc = _derive_xmeml_rate(fps_num, fps_den)

    video_uri = path_to_premiere_uri(video_path)

    plan_audio_info = plan.get("ses_kanallari") or {}
    aux_tracks = detect_auxiliary_audio_tracks(
        video_path=video_path,
        audio_streams=media["ses_kanallari"],
        plan_audio_info=plan_audio_info,
        include_mix=include_mix,
    )
    exported_wavs = export_auxiliary_wavs(
        video_path=video_path,
        aux_tracks=aux_tracks,
        output_dir=output_dir,
        exact_duration_sec=exact_duration_sec,
        reuse_wav=reuse_wav,
    )

    # Pre-calculate valid frame-accurate clips
    valid_clips: list[dict[str, Any]] = []
    timeline_cursor = 0
    marker_counts: dict[str, int] = {"Aksiyon": 0, "Anlatim": 0, "Kontrol": 0}

    for raw_clip in plan.get("klipler", []):
        in_frame = max(0, int(round(float(raw_clip["start_sec"]) * fps_float)))
        out_frame = min(total_frames, int(round(float(raw_clip["end_sec"]) * fps_float)))
        dur_frames = out_frame - in_frame
        if dur_frames <= 0:
            continue

        idx = len(valid_clips) + 1
        label = str(raw_clip.get("etiket", "Anlatim"))
        reason = str(raw_clip.get("sebep", ""))
        marker_counts[label] = marker_counts.get(label, 0) + 1

        valid_clips.append(
            {
                "idx": idx,
                "in": in_frame,
                "out": out_frame,
                "start": timeline_cursor,
                "end": timeline_cursor + dur_frames,
                "label": label,
                "reason": reason,
            }
        )
        timeline_cursor += dur_frames

    xmeml = ET.Element("xmeml", {"version": "5"})
    sequence = ET.SubElement(xmeml, "sequence", {"id": "sequence-kliptakt-1"})
    ET.SubElement(sequence, "name").text = (
        f"{video_path.stem} - KlipTakt Shorts (9:16)"
        if vertical_9x16
        else f"{video_path.stem} - KlipTakt"
    )
    ET.SubElement(sequence, "duration").text = str(timeline_cursor)
    _append_rate(sequence, timebase, is_ntsc)
    _append_timecode(sequence, timebase, is_ntsc)

    seq_media = ET.SubElement(sequence, "media")

    # ---------------- VIDEO SECTION (V1) ----------------
    video_sec = ET.SubElement(seq_media, "video")
    v_format = ET.SubElement(video_sec, "format")
    v_sc = ET.SubElement(v_format, "samplecharacteristics")
    _append_rate(v_sc, timebase, is_ntsc)
    ET.SubElement(v_sc, "width").text = "1080" if vertical_9x16 else str(media["width"])
    ET.SubElement(v_sc, "height").text = "1920" if vertical_9x16 else str(media["height"])
    ET.SubElement(v_sc, "anamorphic").text = "FALSE"
    ET.SubElement(v_sc, "pixelaspectratio").text = "square"
    ET.SubElement(v_sc, "fielddominance").text = "none"

    v1_track = ET.SubElement(video_sec, "track")
    ET.SubElement(v1_track, "enabled").text = "TRUE"
    ET.SubElement(v1_track, "locked").text = "FALSE"

    file_video_defined = False

    def _attach_video_file_node(parent_clipitem: ET.Element) -> None:
        nonlocal file_video_defined
        if file_video_defined:
            ET.SubElement(parent_clipitem, "file", {"id": "file-video-main"})
            return
        file_video_defined = True
        f_el = ET.SubElement(parent_clipitem, "file", {"id": "file-video-main"})
        ET.SubElement(f_el, "name").text = video_path.name
        ET.SubElement(f_el, "pathurl").text = video_uri
        _append_rate(f_el, timebase, is_ntsc)
        ET.SubElement(f_el, "duration").text = str(total_frames)
        _append_timecode(f_el, timebase, is_ntsc)
        f_media = ET.SubElement(f_el, "media")
        fv = ET.SubElement(f_media, "video")
        fv_sc = ET.SubElement(fv, "samplecharacteristics")
        _append_rate(fv_sc, timebase, is_ntsc)
        ET.SubElement(fv_sc, "width").text = str(media["width"])
        ET.SubElement(fv_sc, "height").text = str(media["height"])
        ET.SubElement(fv_sc, "anamorphic").text = "FALSE"
        ET.SubElement(fv_sc, "pixelaspectratio").text = "square"
        ET.SubElement(fv_sc, "fielddominance").text = "none"

        fa = ET.SubElement(f_media, "audio")
        fa_sc = ET.SubElement(fa, "samplecharacteristics")
        ET.SubElement(fa_sc, "depth").text = "16"
        ET.SubElement(fa_sc, "samplerate").text = str(media["audio_rate"])
        ET.SubElement(fa, "channelcount").text = str(media["audio_channels"])

    def _attach_symmetric_links(parent_clipitem: ET.Element, clip_idx: int) -> None:
        """Lock V1 + A1 + A2 (+ extra active audio tracks) together in Premiere Pro."""
        # V1 link entry
        lv = ET.SubElement(parent_clipitem, "link")
        ET.SubElement(lv, "linkclipref").text = f"clipitem-v1-{clip_idx}"
        ET.SubElement(lv, "mediatype").text = "video"
        ET.SubElement(lv, "trackindex").text = "1"
        ET.SubElement(lv, "clipindex").text = str(clip_idx)

        # A1 (primary game/desktop audio embedded in video) link entry
        la1 = ET.SubElement(parent_clipitem, "link")
        ET.SubElement(la1, "linkclipref").text = f"clipitem-a1-{clip_idx}"
        ET.SubElement(la1, "mediatype").text = "audio"
        ET.SubElement(la1, "trackindex").text = "1"
        ET.SubElement(la1, "clipindex").text = str(clip_idx)
        ET.SubElement(la1, "groupindex").text = "1"

        # A2..An (separate synced 48kHz WAV tracks, e.g. Microphone on A2)
        for aux_pos in range(len(exported_wavs)):
            track_num = aux_pos + 2
            lax = ET.SubElement(parent_clipitem, "link")
            ET.SubElement(lax, "linkclipref").text = f"clipitem-a{track_num}-{clip_idx}"
            ET.SubElement(lax, "mediatype").text = "audio"
            ET.SubElement(lax, "trackindex").text = str(track_num)
            ET.SubElement(lax, "clipindex").text = str(clip_idx)
            ET.SubElement(lax, "groupindex").text = "1"

    for c in valid_clips:
        idx = c["idx"]
        ci = ET.SubElement(v1_track, "clipitem", {"id": f"clipitem-v1-{idx}"})
        ET.SubElement(ci, "masterclipid").text = "masterclip-video-main"
        ET.SubElement(ci, "name").text = f"Clip {idx:03d} [{c['label']}]"
        ET.SubElement(ci, "enabled").text = "TRUE"
        ET.SubElement(ci, "duration").text = str(total_frames)
        _append_rate(ci, timebase, is_ntsc)
        ET.SubElement(ci, "start").text = str(c["start"])
        ET.SubElement(ci, "end").text = str(c["end"])
        ET.SubElement(ci, "in").text = str(c["in"])
        ET.SubElement(ci, "out").text = str(c["out"])
        _attach_video_file_node(ci)

        mk = ET.SubElement(ci, "marker")
        ET.SubElement(mk, "comment").text = c["reason"]
        ET.SubElement(mk, "name").text = _short_marker_name(c["label"], c["reason"])
        ET.SubElement(mk, "in").text = str(c["in"])
        ET.SubElement(mk, "out").text = "-1"

        _attach_symmetric_links(ci, idx)

    # ---------------- AUDIO SECTION (A1 = Game/Video Audio, A2 = Synced Mic WAV, ...) ----------------
    audio_sec = ET.SubElement(seq_media, "audio")
    ET.SubElement(audio_sec, "numOutputChannels").text = "2"
    a_format = ET.SubElement(audio_sec, "format")
    a_sc = ET.SubElement(a_format, "samplecharacteristics")
    ET.SubElement(a_sc, "depth").text = "16"
    ET.SubElement(a_sc, "samplerate").text = "48000"

    # Track A1: Primary audio from main video container (0:a:0)
    a1_track = ET.SubElement(
        audio_sec,
        "track",
        {"MZ.TrackName": "Game / Desktop", "premiereChannelType": "stereo"},
    )
    ET.SubElement(a1_track, "enabled").text = "TRUE"
    ET.SubElement(a1_track, "locked").text = "FALSE"

    for c in valid_clips:
        idx = c["idx"]
        ci = ET.SubElement(
            a1_track,
            "clipitem",
            {"id": f"clipitem-a1-{idx}", "premiereChannelType": "stereo"},
        )
        ET.SubElement(ci, "masterclipid").text = "masterclip-video-main"
        ET.SubElement(ci, "name").text = f"Clip {idx:03d} [Audio 1]"
        ET.SubElement(ci, "enabled").text = "TRUE"
        ET.SubElement(ci, "duration").text = str(total_frames)
        _append_rate(ci, timebase, is_ntsc)
        ET.SubElement(ci, "start").text = str(c["start"])
        ET.SubElement(ci, "end").text = str(c["end"])
        ET.SubElement(ci, "in").text = str(c["in"])
        ET.SubElement(ci, "out").text = str(c["out"])
        _attach_video_file_node(ci)

        st = ET.SubElement(ci, "sourcetrack")
        ET.SubElement(st, "mediatype").text = "audio"
        ET.SubElement(st, "trackindex").text = "1"

        _attach_symmetric_links(ci, idx)

    # Track A2..An: Separate frame-accurate 48kHz PCM WAV files (e.g. Microphone)
    for aux_pos, aux in enumerate(exported_wavs):
        track_num = aux_pos + 2
        ch_type = "mono" if int(aux["channels"]) == 1 else "stereo"
        ax_track = ET.SubElement(
            audio_sec,
            "track",
            {"MZ.TrackName": aux["etiket_adi"], "premiereChannelType": ch_type},
        )
        ET.SubElement(ax_track, "enabled").text = "TRUE"
        ET.SubElement(ax_track, "locked").text = "FALSE"

        aux_file_defined = False
        file_id = aux["file_id"]
        master_id = f"masterclip-aux-{aux_pos + 1}"

        for c in valid_clips:
            idx = c["idx"]
            ci = ET.SubElement(
                ax_track,
                "clipitem",
                {"id": f"clipitem-a{track_num}-{idx}", "premiereChannelType": ch_type},
            )
            ET.SubElement(ci, "masterclipid").text = master_id
            ET.SubElement(ci, "name").text = f"Clip {idx:03d} [{aux['etiket_adi']}]"
            ET.SubElement(ci, "enabled").text = "TRUE"
            ET.SubElement(ci, "duration").text = str(total_frames)
            _append_rate(ci, timebase, is_ntsc)
            ET.SubElement(ci, "start").text = str(c["start"])
            ET.SubElement(ci, "end").text = str(c["end"])
            ET.SubElement(ci, "in").text = str(c["in"])
            ET.SubElement(ci, "out").text = str(c["out"])

            if not aux_file_defined:
                aux_file_defined = True
                af_el = ET.SubElement(ci, "file", {"id": file_id})
                ET.SubElement(af_el, "name").text = aux["wav_path"].name
                ET.SubElement(af_el, "pathurl").text = aux["premiere_uri"]
                _append_rate(af_el, timebase, is_ntsc)
                ET.SubElement(af_el, "duration").text = str(total_frames)
                _append_timecode(af_el, timebase, is_ntsc)
                af_media = ET.SubElement(af_el, "media")
                afa = ET.SubElement(af_media, "audio")
                afa_sc = ET.SubElement(afa, "samplecharacteristics")
                ET.SubElement(afa_sc, "depth").text = "16"
                ET.SubElement(afa_sc, "samplerate").text = "48000"
                ET.SubElement(afa, "channelcount").text = str(aux["channels"])
            else:
                ET.SubElement(ci, "file", {"id": file_id})

            st = ET.SubElement(ci, "sourcetrack")
            ET.SubElement(st, "mediatype").text = "audio"
            ET.SubElement(st, "trackindex").text = "1"

            _attach_symmetric_links(ci, idx)

    # Sequence-level timeline ruler markers
    for c in valid_clips:
        smk = ET.SubElement(sequence, "marker")
        ET.SubElement(smk, "comment").text = c["reason"]
        ET.SubElement(smk, "name").text = _short_marker_name(c["label"], c["reason"])
        ET.SubElement(smk, "in").text = str(c["start"])
        ET.SubElement(smk, "out").text = "-1"

    ET.indent(xmeml, space="  ")
    xml_body = ET.tostring(xmeml, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + xml_body + "\n"
    output_xml_path.write_text(full_xml, encoding="utf-8")

    return output_xml_path, {
        "format": "premiere_xml",
        "path": str(output_xml_path),
        "clip_count": len(valid_clips),
        "audio_tracks": 1 + len(exported_wavs),
        "timebase": timebase,
        "ntsc": is_ntsc,
        "total_frames": timeline_cursor,
        "total_duration_sec": round(timeline_cursor / fps_float, 3),
        "video_uri": video_uri,
        "aux_wavs": [str(a["wav_path"]) for a in exported_wavs],
        "markers": marker_counts,
    }
