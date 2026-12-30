"""DaVinci Resolve compatible FCPXML v1.9 timeline exporter.
Preserves exact separate synced microphone WAV attachment (lane="-1": child offset == parent start,
child start == parent start, child duration == parent duration), color-coded markers,
and full UTF-8 URL-encoded file URIs for Turkish, Cyrillic, and Chinese paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from exporters import (
    detect_auxiliary_audio_tracks,
    export_auxiliary_wavs,
    path_to_fcpxml_uri,
    probe_timeline_media,
)


def _frames_to_fcpxml_rational(frames: int, fps_num: int, fps_den: int) -> str:
    if frames <= 0:
        return "0s"
    return f"{frames * fps_den}/{fps_num}s"


def _short_marker_title(reason: str, limit: int = 58) -> str:
    single = " ".join(reason.split())
    if len(single) > limit:
        return single[: limit - 3].rstrip() + "..."
    return single


def export_davinci_fcpxml(
    plan_or_path: dict[str, Any] | Path,
    output_fcpxml_path: Path,
    include_mix: bool = False,
    reuse_wav: bool = True,
    vertical_9x16: bool = False,
    trim_aux_wav: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Export rough cut or Shorts plan to DaVinci Resolve FCPXML v1.9 with synced lane='-1' WAV audio."""
    if isinstance(plan_or_path, Path):
        plan = json.loads(plan_or_path.read_text(encoding="utf-8"))
    else:
        plan = plan_or_path

    video_path = Path(plan["video_yolu"]).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    output_fcpxml_path = output_fcpxml_path.resolve()
    output_dir = output_fcpxml_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    media = probe_timeline_media(video_path)
    fps_num = int(media["fps_num"])
    fps_den = int(media["fps_den"])
    fps_float = float(media["fps_float"])
    total_frames = int(media["total_frames"])
    exact_duration_sec = total_frames / fps_float

    frame_dur = f"{fps_den}/{fps_num}s"
    asset_dur = _frames_to_fcpxml_rational(total_frames, fps_num, fps_den)
    fps_int = int(round(fps_float))
    video_uri = path_to_fcpxml_uri(video_path)
    audio_rate_label = "48k" if media["audio_rate"] == 48000 else f"{media['audio_rate'] // 1000}k"

    plan_audio_info = plan.get("ses_kanallari") or {}
    aux_tracks = detect_auxiliary_audio_tracks(
        video_path=video_path,
        audio_streams=media["ses_kanallari"],
        plan_audio_info=plan_audio_info,
        include_mix=include_mix,
    )

    valid_plan_clips: list[tuple[dict[str, Any], int, int]] = []
    for clip in plan.get("klipler", []):
        sf = max(0, int(round(float(clip["start_sec"]) * fps_float)))
        ef = min(total_frames, int(round(float(clip["end_sec"]) * fps_float)))
        if ef - sf > 0:
            valid_plan_clips.append((clip, sf, ef))

    if trim_aux_wav and valid_plan_clips:
        trim_start_frame = min(sf for _, sf, _ in valid_plan_clips)
        trim_end_frame = max(ef for _, _, ef in valid_plan_clips)
        trim_total_frames = trim_end_frame - trim_start_frame
        aux_asset_dur = _frames_to_fcpxml_rational(trim_total_frames, fps_num, fps_den)
        exported_wavs = export_auxiliary_wavs(
            video_path=video_path,
            aux_tracks=aux_tracks,
            output_dir=output_dir,
            exact_duration_sec=trim_total_frames / fps_float,
            reuse_wav=False,
            trim_start_sec=trim_start_frame / fps_float,
            filename_prefix=output_fcpxml_path.stem,
        )
    else:
        trim_start_frame = 0
        aux_asset_dur = asset_dur
        exported_wavs = export_auxiliary_wavs(
            video_path=video_path,
            aux_tracks=aux_tracks,
            output_dir=output_dir,
            exact_duration_sec=exact_duration_sec,
            reuse_wav=reuse_wav,
        )

    fcpxml = ET.Element("fcpxml", {"version": "1.9"})
    resources = ET.SubElement(fcpxml, "resources")

    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat{media['height']}p{fps_int}",
            "frameDuration": frame_dur,
            "width": str(media["width"]),
            "height": str(media["height"]),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    seq_format_id = "r1"
    if vertical_9x16:
        seq_format_id = "r_vert"
        ET.SubElement(
            resources,
            "format",
            {
                "id": "r_vert",
                "name": f"FFVideoFormat1080x1920p{fps_int}",
                "frameDuration": frame_dur,
                "width": "1080",
                "height": "1920",
                "colorSpace": "1-1-1 (Rec. 709)",
            },
        )

    video_asset = ET.SubElement(
        resources,
        "asset",
        {
            "id": "r2",
            "name": video_path.name,
            "start": "0s",
            "duration": asset_dur,
            "hasVideo": "1",
            "format": "r1",
            "hasAudio": "1",
            "audioSources": str(media["audio_sources"]),
            "audioChannels": str(media["audio_channels"]),
            "audioRate": str(media["audio_rate"]),
        },
    )
    ET.SubElement(video_asset, "media-rep", {"kind": "original-media", "src": video_uri})

    for aux in exported_wavs:
        aux_asset = ET.SubElement(
            resources,
            "asset",
            {
                "id": aux["asset_id"],
                "name": aux["wav_path"].name,
                "start": "0s",
                "duration": aux_asset_dur,
                "hasVideo": "0",
                "hasAudio": "1",
                "audioSources": "1",
                "audioChannels": str(aux["channels"]),
                "audioRate": str(aux["sample_rate"]),
            },
        )
        ET.SubElement(aux_asset, "media-rep", {"kind": "original-media", "src": aux["fcpxml_uri"]})

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(
        library,
        "event",
        {"name": "KlipTakt Shorts 9:16" if vertical_9x16 else "KlipTakt Rough Cut"},
    )
    project = ET.SubElement(
        event,
        "project",
        {
            "name": (
                f"{video_path.stem} - KlipTakt Shorts"
                if vertical_9x16
                else f"{video_path.stem} - KlipTakt"
            )
        },
    )
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": seq_format_id,
            "duration": "0s",
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": audio_rate_label,
        },
    )
    spine = ET.SubElement(sequence, "spine")

    offset_frames = 0
    added_clips = 0
    connected_audio_clips = 0
    marker_counts: dict[str, int] = {"Aksiyon": 0, "Anlatim": 0, "Kontrol": 0}

    for clip, start_frame, end_frame in valid_plan_clips:
        dur_frames = end_frame - start_frame
        added_clips += 1
        label = str(clip.get("etiket", "Anlatim"))
        marker_counts[label] = marker_counts.get(label, 0) + 1
        reason = str(clip.get("sebep", ""))
        is_disabled = bool(clip.get("disabled", False))
        drop_reason = str(clip.get("drop_reason") or "").strip()

        offset_str = _frames_to_fcpxml_rational(offset_frames, fps_num, fps_den)
        start_str = _frames_to_fcpxml_rational(start_frame, fps_num, fps_den)
        aux_start_str = _frames_to_fcpxml_rational(start_frame - trim_start_frame, fps_num, fps_den)
        dur_str = _frames_to_fcpxml_rational(dur_frames, fps_num, fps_den)

        spine_attrs: dict[str, str] = {
            "ref": "r2",
            "offset": offset_str,
            "name": f"Clip {added_clips:03d} [{label}]",
            "start": start_str,
            "duration": dur_str,
            "format": "r1",
            "tcFormat": "NDF",
        }
        if is_disabled:
            spine_attrs["enabled"] = "0"

        asset_clip = ET.SubElement(spine, "asset-clip", spine_attrs)

        # Optional 9:16 Split-Screen Facecam (2-layer: V1 main 1416px + V2 lane="1" facecam 500px)
        split_info = clip.get("split_facecam") if vertical_9x16 else None
        crop_x_val = clip.get("crop_x")
        if split_info:
            src_w = max(1.0, float(media["width"]))
            src_h = max(1.0, float(media["height"]))
            top_h = float(split_info.get("top_height", 1416))
            bot_h = float(split_info.get("bottom_height", 500))
            bot_trim_pct = (bot_h / 1920.0) * 100.0
            top_pos_y = ((1920.0 - top_h) / 2.0 / 1920.0) * 100.0
            bot_pos_y = -((1920.0 - bot_h) / 2.0 / 1920.0) * 100.0

            s_content = split_info.get("content_box") or clip.get("content_box")
            if s_content and len(s_content) == 4:
                rx, _, rw, _ = (float(v) for v in s_content)
                main_cx = (rx + rw / 2.0) / src_w
            else:
                main_cx = float(split_info.get("main_crop_x", 0.5))

            scaled_w = top_h * (src_w / src_h)
            main_pos_x = ((0.5 - main_cx) * scaled_w / 1920.0) * 100.0
            ac = ET.SubElement(asset_clip, "adjust-crop", {"mode": "trim"})
            ET.SubElement(ac, "trim-rect", {"bottom": f"{bot_trim_pct:.2f}"})
            ET.SubElement(
                asset_clip,
                "adjust-transform",
                {"position": f"{main_pos_x:.2f} {top_pos_y:.2f}"},
            )

            cam_x, cam_y, cam_w, cam_h = (float(v) for v in split_info["cam_box"])
            left_pct = max(0.0, (cam_x / src_w) * 100.0)
            right_pct = max(0.0, ((src_w - (cam_x + cam_w)) / src_w) * 100.0)
            top_pct = max(0.0, (cam_y / src_h) * 100.0)
            bot_pct = max(0.0, ((src_h - (cam_y + cam_h)) / src_h) * 100.0)
            cam_scale = max(1.0, max(1080.0 / max(1.0, cam_w), bot_h / max(1.0, cam_h)))

            cam_attrs: dict[str, str] = {
                "ref": "r2",
                "lane": "1",
                "offset": start_str,
                "name": f"Clip {added_clips:03d} [Facecam V2]",
                "start": start_str,
                "duration": dur_str,
                "format": "r1",
                "tcFormat": "NDF",
            }
            if is_disabled:
                cam_attrs["enabled"] = "0"
            cam_clip = ET.SubElement(asset_clip, "asset-clip", cam_attrs)
            cac = ET.SubElement(cam_clip, "adjust-crop", {"mode": "trim"})
            ET.SubElement(
                cac,
                "trim-rect",
                {
                    "left": f"{left_pct:.2f}",
                    "right": f"{right_pct:.2f}",
                    "top": f"{top_pct:.2f}",
                    "bottom": f"{bot_pct:.2f}",
                },
            )
            ET.SubElement(
                cam_clip,
                "adjust-transform",
                {
                    "position": f"0 {bot_pos_y:.2f}",
                    "scale": f"{cam_scale:.2f} {cam_scale:.2f}",
                },
            )
        elif vertical_9x16 and clip.get("layout_type") == "screen_fit":
            src_w = max(1.0, float(media["width"]))
            src_h = max(1.0, float(media["height"]))
            c_box = clip.get("content_box")
            base_scale = 1920.0 / src_h
            # Full-width 16:9 card (1080x608) placed at y=480..1088 (center y=784 -> +9.17% upward in FCPXML)
            card_pos_y = ((960.0 - (480.0 + 304.0)) / 1920.0) * 100.0
            has_subcrop = False
            if c_box and len(c_box) == 4:
                rx, ry, rw, rh = (float(v) for v in c_box)
                left_pct = max(0.0, (rx / src_w) * 100.0)
                right_pct = max(0.0, ((src_w - (rx + rw)) / src_w) * 100.0)
                top_pct = max(0.0, (ry / src_h) * 100.0)
                bot_pct = max(0.0, ((src_h - (ry + rh)) / src_h) * 100.0)
                if left_pct > 0.01 or right_pct > 0.01 or top_pct > 0.01 or bot_pct > 0.01:
                    has_subcrop = True
                    ac = ET.SubElement(asset_clip, "adjust-crop", {"mode": "trim"})
                    ET.SubElement(
                        ac,
                        "trim-rect",
                        {
                            "left": f"{left_pct:.2f}",
                            "right": f"{right_pct:.2f}",
                            "top": f"{top_pct:.2f}",
                            "bottom": f"{bot_pct:.2f}",
                        },
                    )
                    fit_scale = min(1080.0 / max(1.0, rw), 608.0 / max(1.0, rh)) / base_scale
            if not has_subcrop:
                fit_scale = min(1080.0 / src_w, 608.0 / src_h) / base_scale
            fit_scale = max(0.2, min(2.5, fit_scale))
            ET.SubElement(
                asset_clip,
                "adjust-transform",
                {"position": f"0 {card_pos_y:.2f}", "scale": f"{fit_scale:.2f} {fit_scale:.2f}"},
            )
        elif vertical_9x16 and crop_x_val is not None:
            cx = float(crop_x_val)
            if abs(cx - 0.5) > 0.005:
                scaled_w = 1920.0 * (float(media["width"]) / max(1.0, float(media["height"])))
                pos_x = ((0.5 - cx) * scaled_w / 1920.0) * 100.0
                ET.SubElement(asset_clip, "adjust-transform", {"position": f"{pos_x:.2f} 0"})

        # CRITICAL SYNC RULE (FCPXML v1.9):
        # Connected <asset-clip> elements MUST precede <marker> and satisfy:
        # child offset == parent start, child start == local offset in WAV (0s for trimmed Shorts WAV,
        # parent start for full-length WAV), child duration == parent duration.
        for aux in exported_wavs:
            aux_attrs: dict[str, str] = {
                "ref": aux["asset_id"],
                "lane": str(aux["lane"]),
                "offset": start_str,
                "name": f"Clip {added_clips:03d} [{aux['etiket_adi']}]",
                "start": aux_start_str,
                "duration": dur_str,
                "audioRole": aux["audio_role"],
            }
            if is_disabled:
                aux_attrs["enabled"] = "0"
            ET.SubElement(asset_clip, "asset-clip", aux_attrs)
            connected_audio_clips += 1

        if is_disabled:
            note_txt = drop_reason or reason or "AI-Eleme"
            marker_attrs: dict[str, str] = {
                "start": start_str,
                "duration": frame_dur,
                "value": f"[AI-Eleme] {_short_marker_title(note_txt)}",
                "note": note_txt,
                "completed": "0",
            }
        else:
            marker_attrs = {
                "start": start_str,
                "duration": frame_dur,
                "value": f"[{label}] {_short_marker_title(reason)}",
                "note": reason,
            }
            if label == "Aksiyon":
                marker_attrs["completed"] = "1"
            elif label == "Kontrol":
                marker_attrs["completed"] = "0"

        ET.SubElement(asset_clip, "marker", marker_attrs)
        offset_frames += dur_frames

    sequence.set("duration", _frames_to_fcpxml_rational(offset_frames, fps_num, fps_den))

    ET.indent(fcpxml, space="  ")
    xml_body = ET.tostring(fcpxml, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n"
    output_fcpxml_path.write_text(full_xml, encoding="utf-8")

    return output_fcpxml_path, {
        "format": "fcpxml",
        "path": str(output_fcpxml_path),
        "clip_count": added_clips,
        "connected_audio_clips": connected_audio_clips,
        "total_frames": offset_frames,
        "total_duration_sec": round(offset_frames / fps_float, 3),
        "fps": f"{fps_num}/{fps_den}",
        "video_uri": video_uri,
        "aux_wavs": [str(a["wav_path"]) for a in exported_wavs],
        "markers": marker_counts,
    }
