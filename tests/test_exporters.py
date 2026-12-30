from __future__ import annotations

from pathlib import Path
from unittest import mock
import xml.etree.ElementTree as ET

import pytest

from core.cancellation import OperationCancelled, ProcessController, set_active_controller
from exporters import export_auxiliary_wavs, path_to_fcpxml_uri, path_to_premiere_uri
from exporters.davinci_fcpxml import export_davinci_fcpxml
from exporters.premiere_xml import _derive_xmeml_rate, export_premiere_xml


def test_unicode_uri_encoding() -> None:
    p = Path("C:/Kayıtlar/Видео 测试/clip 01.mp4")
    fcpx = path_to_fcpxml_uri(p)
    prem = path_to_premiere_uri(p)
    assert fcpx.startswith("file:///")
    assert prem.startswith("file://localhost/")
    assert "%3a/" in prem.lower()
    assert "%20" in fcpx and "%20" in prem
    assert "测试" not in fcpx and "Видео" not in prem


def test_derive_xmeml_rate() -> None:
    assert _derive_xmeml_rate(30000, 1001) == (30, True)
    assert _derive_xmeml_rate(60000, 1001) == (60, True)
    assert _derive_xmeml_rate(60, 1) == (60, False)


def _mock_media(fps_num: int = 60, fps_den: int = 1) -> dict:
    fps_f = fps_num / fps_den
    return {
        "width": 1920,
        "height": 1080,
        "fps_num": fps_num,
        "fps_den": fps_den,
        "fps_float": fps_f,
        "total_frames": int(round(60.0 * fps_f)),
        "duration_sec": 60.0,
        "audio_sources": 2,
        "audio_channels": 2,
        "audio_rate": 48000,
        "ses_kanallari": [
            {"akis_indeksi": 0, "kanal_no": 1, "ad": "Game", "channels": 2, "sample_rate": 48000, "bit_rate": 192000},
            {"akis_indeksi": 1, "kanal_no": 2, "ad": "Mic", "channels": 1, "sample_rate": 48000, "bit_rate": 128000},
        ],
    }


def _mock_aux(tmp_path: Path) -> list[dict]:
    wav = tmp_path / "mic.wav"
    wav.write_bytes(b"0" * 2048)
    return [
        {
            "asset_id": "r3",
            "file_id": "file-aux-1",
            "lane": -1,
            "wav_path": wav,
            "fcpxml_uri": path_to_fcpxml_uri(wav),
            "premiere_uri": path_to_premiere_uri(wav),
            "channels": 1,
            "sample_rate": 48000,
            "kanal_no": 2,
            "etiket_adi": "Mikrofon",
            "audio_role": "dialogue",
        }
    ]


def test_export_davinci_fcpxml_lane_sync_and_split_screen_fit(tmp_path: Path) -> None:
    video = tmp_path / "türkçe_видео.mp4"
    video.write_bytes(b"v")
    plan = {
        "video_yolu": str(video),
        "ses_kanallari": {"mikrofon_kanal_no": 2, "oyun_kanal_no": 1, "miks_kanal_no": None},
        "klipler": [
            {
                "start_sec": 5.0,
                "end_sec": 15.0,
                "etiket": "Aksiyon",
                "sebep": "Split scene",
                "layout_type": "split_facecam",
                "content_box": [200, 80, 840, 896],
                "split_facecam": {
                    "cam_box": [1500, 700, 360, 290],
                    "corner": "bottom_right",
                    "main_crop_x": 0.44,
                    "top_height": 1416,
                    "bottom_height": 500,
                    "content_box": [200, 80, 840, 896],
                },
            },
            {
                "start_sec": 15.0,
                "end_sec": 25.0,
                "etiket": "Anlatim",
                "sebep": "Screen fit",
                "layout_type": "screen_fit",
                "content_box": [0, 0, 1920, 1080],
            },
        ],
    }
    out_xml = tmp_path / "out.fcpxml"
    with (
        mock.patch("exporters.davinci_fcpxml.probe_timeline_media", return_value=_mock_media()),
        mock.patch("exporters.davinci_fcpxml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.davinci_fcpxml.export_auxiliary_wavs", return_value=_mock_aux(tmp_path)),
    ):
        export_davinci_fcpxml(plan, out_xml, vertical_9x16=True)

    root = ET.fromstring(out_xml.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    assert root.attrib["version"] == "1.9"
    spine_clips = root.findall(".//spine/asset-clip")
    assert len(spine_clips) == 2

    c0 = spine_clips[0]
    children_tags = [el.tag for el in list(c0)]
    assert children_tags.index("asset-clip") < children_tags.index("marker")
    audio_child = next(el for el in c0.findall("asset-clip") if el.attrib.get("lane") == "-1")
    assert audio_child.attrib["offset"] == c0.attrib["start"]
    assert audio_child.attrib["start"] == c0.attrib["start"]
    assert audio_child.attrib["duration"] == c0.attrib["duration"]
    # 1416/500 parity checks
    trim = c0.find("adjust-crop/trim-rect")
    assert trim is not None and trim.attrib["bottom"] == "26.04"
    v2 = next(el for el in c0.findall("asset-clip") if el.attrib.get("lane") == "1")
    v2_t = v2.find("adjust-transform")
    assert v2_t is not None and v2_t.attrib["position"] == "0 -36.98"

    c1 = spine_clips[1]
    assert c1.find("adjust-crop") is None
    c1_t = c1.find("adjust-transform")
    assert c1_t is not None
    assert c1_t.attrib["position"] == "0 9.17"
    assert c1_t.attrib["scale"] == "0.32 0.32"


def test_export_premiere_xml_ntsc_links_and_split_screen_fit(tmp_path: Path) -> None:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"v")
    plan = {
        "video_yolu": str(video),
        "ses_kanallari": {"mikrofon_kanal_no": 2, "oyun_kanal_no": 1, "miks_kanal_no": None},
        "klipler": [
            {
                "start_sec": 2.0,
                "end_sec": 12.0,
                "etiket": "Anlatim",
                "sebep": "Split",
                "layout_type": "split_facecam",
                "split_facecam": {
                    "cam_box": [1500, 700, 360, 290],
                    "corner": "bottom_right",
                    "main_crop_x": 0.44,
                    "top_height": 1416,
                    "bottom_height": 500,
                    "content_box": [200, 80, 840, 896],
                },
            },
            {
                "start_sec": 12.0,
                "end_sec": 22.0,
                "etiket": "Anlatim",
                "sebep": "Screen fit",
                "layout_type": "screen_fit",
                "content_box": [0, 0, 1920, 1080],
            },
        ],
    }
    out_xml = tmp_path / "out.xml"
    with (
        mock.patch("exporters.premiere_xml.probe_timeline_media", return_value=_mock_media(30000, 1001)),
        mock.patch("exporters.premiere_xml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.premiere_xml.export_auxiliary_wavs", return_value=_mock_aux(tmp_path)),
    ):
        export_premiere_xml(plan, out_xml, vertical_9x16=True)

    root = ET.fromstring(out_xml.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    assert root.attrib["version"] == "5"
    assert root.findtext("sequence/rate/timebase") == "30"
    assert root.findtext("sequence/rate/ntsc") == "TRUE"
    v1_clip = root.find("sequence/media/video/track[1]/clipitem[1]")
    assert v1_clip is not None
    link_refs = [el.findtext("linkclipref") for el in v1_clip.findall("link")]
    assert link_refs == ["clipitem-v1-1", "clipitem-a1-1", "clipitem-a2-1"]
    assert "26.04" in ET.tostring(v1_clip, encoding="unicode")
    v2_vert = root.findtext("sequence/media/video/track[2]/clipitem[1]/filter[2]/effect/parameter[2]/value/vert")
    assert v2_vert == "0.3698"
    v1_c2 = root.find("sequence/media/video/track[1]/clipitem[2]")
    assert v1_c2 is not None
    assert not any(el.findtext("effect/effectid") == "crop" for el in v1_c2.findall("filter"))
    assert v1_c2.findtext("filter/effect/parameter[parameterid='scale']/value") == "31.64"
    assert v1_c2.findtext("filter/effect/parameter[parameterid='center']/value/vert") == "-0.0917"


def test_render_short_video_screen_fit_filter_chain(tmp_path: Path) -> None:
    from core.shorts_ai import SelectedShortClip
    from core.shorts_render import render_short_video
    from core.smart_reframe import ReframeShot

    captured: dict[str, list[str]] = {}

    def _fake_run(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        captured["cmd"] = list(cmd)
        (work_dir / "out_final.mp4").write_bytes(b"mp4")

    src = tmp_path / "src.mp4"
    src.write_bytes(b"v")
    out = tmp_path / "out.mp4"
    clip = SelectedShortClip("00:00:00", "00:00:10", 0.0, 10.0, "T", "D", "R")
    shots = [ReframeShot(0.0, 10.5, 0.5, "screen_fit", content_box=(0, 0, 1920, 1080))]

    with (
        mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_fake_run),
    ):
        render_short_video(
            source_video=src,
            clip=clip,
            ass_subtitle_path=tmp_path / "missing.ass",
            output_mp4_path=out,
            burn_subtitles=False,
            audio_stream_indices=[0],
            reframe_shots=shots,
        )

    cmd = captured["cmd"]
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "crop=iw*0.70:ih*0.70:iw*0.15:ih*0.15" in fc
    assert "gblur=sigma=36" in fc
    assert "eq=brightness=-0.38:saturation=0.45" in fc
    assert "scale=1080:608:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos" in fc
    assert "pad=iw:ih+4:0:2:color=0x111111" in fc
    assert "overlay=(W-w)/2:480" in fc


def test_export_auxiliary_wavs_respects_cancellation(tmp_path: Path) -> None:
    ctrl = ProcessController()
    ctrl.cancel(stage="test")
    set_active_controller(ctrl)
    try:
        with (
            mock.patch("exporters.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
            pytest.raises(OperationCancelled),
        ):
            export_auxiliary_wavs(
                video_path=tmp_path / "v.mp4",
                aux_tracks=[{"akis_indeksi": 1, "kanal_no": 2, "rol_dosya": "mikrofon", "etiket_adi": "Mikrofon", "audio_role": "dialogue", "channels": 1}],
                output_dir=tmp_path,
                exact_duration_sec=10.0,
                reuse_wav=False,
            )
    finally:
        set_active_controller(None)


def test_three_track_nle_exports_t1mic_t2game_t3discord(tmp_path: Path) -> None:
    from exporters import detect_auxiliary_audio_tracks

    video = tmp_path / "three_track.mp4"
    video.write_bytes(b"v")
    media_3 = {
        "width": 1920,
        "height": 1080,
        "fps_num": 60,
        "fps_den": 1,
        "fps_float": 60.0,
        "total_frames": 3600,
        "duration_sec": 60.0,
        "audio_sources": 3,
        "audio_channels": 2,
        "audio_rate": 48000,
        "ses_kanallari": [
            {"akis_indeksi": 0, "kanal_no": 1, "ad": "Mic", "channels": 1, "sample_rate": 48000, "bit_rate": 128000},
            {"akis_indeksi": 1, "kanal_no": 2, "ad": "Game", "channels": 2, "sample_rate": 48000, "bit_rate": 192000},
            {"akis_indeksi": 2, "kanal_no": 3, "ad": "Discord", "channels": 2, "sample_rate": 48000, "bit_rate": 128000},
        ],
    }
    plan_audio = {
        "mikrofon_kanal_no": 1,
        "oyun_kanal_no": 2,
        "ikincil_konusma_kanal_no": 3,
        "miks_kanal_no": None,
    }
    with mock.patch("exporters.volumedetect_stream", side_effect=[(-18.0, -1.0), (-29.0, -6.0)]):
        aux = detect_auxiliary_audio_tracks(video, media_3["ses_kanallari"], plan_audio)
    assert [a["kanal_no"] for a in aux] == [2, 3]
    assert [a["etiket_adi"] for a in aux] == ["Oyun", "Discord"]

    wav2 = tmp_path / "t2.wav"
    wav3 = tmp_path / "t3.wav"
    wav2.write_bytes(b"0" * 2048)
    wav3.write_bytes(b"0" * 2048)
    exported_aux = [
        {
            "asset_id": "r3",
            "file_id": "file-aux-1",
            "lane": -1,
            "wav_path": wav2,
            "fcpxml_uri": path_to_fcpxml_uri(wav2),
            "premiere_uri": path_to_premiere_uri(wav2),
            "channels": 2,
            "sample_rate": 48000,
            "kanal_no": 2,
            "etiket_adi": "Oyun",
            "audio_role": "effects",
        },
        {
            "asset_id": "r4",
            "file_id": "file-aux-2",
            "lane": -2,
            "wav_path": wav3,
            "fcpxml_uri": path_to_fcpxml_uri(wav3),
            "premiere_uri": path_to_premiere_uri(wav3),
            "channels": 2,
            "sample_rate": 48000,
            "kanal_no": 3,
            "etiket_adi": "Discord",
            "audio_role": "dialogue",
        },
    ]
    plan = {
        "video_yolu": str(video),
        "ses_kanallari": plan_audio,
        "klipler": [{"start_sec": 10.0, "end_sec": 18.0, "etiket": "Anlatim", "sebep": "Discord chat"}],
    }

    out_fcpxml = tmp_path / "three.fcpxml"
    with (
        mock.patch("exporters.davinci_fcpxml.probe_timeline_media", return_value=media_3),
        mock.patch("exporters.davinci_fcpxml.detect_auxiliary_audio_tracks", return_value=aux),
        mock.patch("exporters.davinci_fcpxml.export_auxiliary_wavs", return_value=exported_aux),
    ):
        _, meta_dv = export_davinci_fcpxml(plan, out_fcpxml)
    assert meta_dv["connected_audio_clips"] == 2
    dv_root = ET.fromstring(out_fcpxml.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    spine_clip = dv_root.find(".//spine/asset-clip")
    assert spine_clip is not None
    child_tags = [el.tag for el in list(spine_clip)]
    assert child_tags.index("marker") == 2
    lanes = [el.attrib["lane"] for el in spine_clip.findall("asset-clip")]
    assert lanes == ["-1", "-2"]
    for ac in spine_clip.findall("asset-clip"):
        assert ac.attrib["offset"] == spine_clip.attrib["start"]
        assert ac.attrib["start"] == spine_clip.attrib["start"]
        assert ac.attrib["duration"] == spine_clip.attrib["duration"]

    out_xml = tmp_path / "three.xml"
    with (
        mock.patch("exporters.premiere_xml.probe_timeline_media", return_value=media_3),
        mock.patch("exporters.premiere_xml.detect_auxiliary_audio_tracks", return_value=aux),
        mock.patch("exporters.premiere_xml.export_auxiliary_wavs", return_value=exported_aux),
    ):
        _, meta_pr = export_premiere_xml(plan, out_xml)
    assert meta_pr["audio_tracks"] == 3
    pr_root = ET.fromstring(out_xml.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    audio_tracks = pr_root.findall("sequence/media/audio/track")
    assert [t.attrib["MZ.TrackName"] for t in audio_tracks] == ["Mikrofon", "Oyun", "Discord"]
    v1_clip = pr_root.find("sequence/media/video/track[1]/clipitem[1]")
    assert v1_clip is not None
    link_refs = [el.findtext("linkclipref") for el in v1_clip.findall("link")]
    assert link_refs == ["clipitem-v1-1", "clipitem-a1-1", "clipitem-a2-1", "clipitem-a3-1"]


def test_disabled_clips_sync_across_three_audio_tracks(tmp_path: Path) -> None:
    video = tmp_path / "ai_edit_3ch.mp4"
    video.write_bytes(b"v")
    media_3 = {
        "width": 1920,
        "height": 1080,
        "fps_num": 60,
        "fps_den": 1,
        "fps_float": 60.0,
        "total_frames": 3600,
        "duration_sec": 60.0,
        "audio_sources": 3,
        "audio_channels": 2,
        "audio_rate": 48000,
        "ses_kanallari": [
            {"akis_indeksi": 0, "kanal_no": 1, "ad": "Mic", "channels": 1, "sample_rate": 48000, "bit_rate": 128000},
            {"akis_indeksi": 1, "kanal_no": 2, "ad": "Game", "channels": 2, "sample_rate": 48000, "bit_rate": 192000},
            {"akis_indeksi": 2, "kanal_no": 3, "ad": "Discord", "channels": 2, "sample_rate": 48000, "bit_rate": 128000},
        ],
    }
    plan_audio = {
        "mikrofon_kanal_no": 1,
        "oyun_kanal_no": 2,
        "ikincil_konusma_kanal_no": 3,
        "miks_kanal_no": None,
    }
    wav2 = tmp_path / "t2.wav"
    wav3 = tmp_path / "t3.wav"
    wav2.write_bytes(b"0" * 2048)
    wav3.write_bytes(b"0" * 2048)
    exported_aux = [
        {
            "asset_id": "r3",
            "file_id": "file-aux-1",
            "lane": -1,
            "wav_path": wav2,
            "fcpxml_uri": path_to_fcpxml_uri(wav2),
            "premiere_uri": path_to_premiere_uri(wav2),
            "channels": 2,
            "sample_rate": 48000,
            "kanal_no": 2,
            "etiket_adi": "Oyun",
            "audio_role": "effects",
        },
        {
            "asset_id": "r4",
            "file_id": "file-aux-2",
            "lane": -2,
            "wav_path": wav3,
            "fcpxml_uri": path_to_fcpxml_uri(wav3),
            "premiere_uri": path_to_premiere_uri(wav3),
            "channels": 2,
            "sample_rate": 48000,
            "kanal_no": 3,
            "etiket_adi": "Discord",
            "audio_role": "dialogue",
        },
    ]
    plan = {
        "video_yolu": str(video),
        "ses_kanallari": plan_audio,
        "klipler": [
            {"start_sec": 0.0, "end_sec": 8.0, "etiket": "Anlatim", "sebep": "Kept intro"},
            {
                "start_sec": 8.0,
                "end_sec": 14.0,
                "etiket": "AI-Eleme",
                "sebep": "retake",
                "disabled": True,
                "drop_reason": "retake: duplicate intro",
            },
        ],
    }

    # DaVinci FCPXML v1.9: disabled clip has enabled="0" on spine + lane="-1" + lane="-2" + [AI-Eleme] marker
    out_fcpxml = tmp_path / "ai_dis.fcpxml"
    with (
        mock.patch("exporters.davinci_fcpxml.probe_timeline_media", return_value=media_3),
        mock.patch("exporters.davinci_fcpxml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.davinci_fcpxml.export_auxiliary_wavs", return_value=exported_aux),
    ):
        export_davinci_fcpxml(plan, out_fcpxml)
    dv_root = ET.fromstring(out_fcpxml.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    spine_clips = dv_root.findall(".//spine/asset-clip")
    assert len(spine_clips) == 2
    assert "enabled" not in spine_clips[0].attrib
    for ac in spine_clips[0].findall("asset-clip"):
        assert "enabled" not in ac.attrib
    assert spine_clips[1].attrib.get("enabled") == "0"
    for lane in ("-1", "-2"):
        child = next(ac for ac in spine_clips[1].findall("asset-clip") if ac.attrib.get("lane") == lane)
        assert child.attrib.get("enabled") == "0"
    mk = spine_clips[1].find("marker")
    assert mk is not None and mk.attrib["value"].startswith("[AI-Eleme]")
    assert mk.attrib["note"] == "retake: duplicate intro"

    # Premiere XMEML v5: disabled clip has <enabled>FALSE</enabled> on V1, A1, A2, A3 + symmetric <link>
    out_xml = tmp_path / "ai_dis.xml"
    with (
        mock.patch("exporters.premiere_xml.probe_timeline_media", return_value=media_3),
        mock.patch("exporters.premiere_xml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.premiere_xml.export_auxiliary_wavs", return_value=exported_aux),
    ):
        export_premiere_xml(plan, out_xml)
    pr_root = ET.fromstring(out_xml.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    v1_clips = pr_root.findall("sequence/media/video/track[1]/clipitem")
    assert [c.findtext("enabled") for c in v1_clips] == ["TRUE", "FALSE"]
    assert v1_clips[1].findtext("marker/name").startswith("[AI-Eleme]")
    assert v1_clips[1].findtext("marker/comment") == "retake: duplicate intro"
    assert [el.findtext("linkclipref") for el in v1_clips[1].findall("link")] == [
        "clipitem-v1-2",
        "clipitem-a1-2",
        "clipitem-a2-2",
        "clipitem-a3-2",
    ]
    for a_idx in (1, 2, 3):
        a_clips = pr_root.findall(f"sequence/media/audio/track[{a_idx}]/clipitem")
        assert [c.findtext("enabled") for c in a_clips] == ["TRUE", "FALSE"]
    seq_markers = pr_root.findall("sequence/marker")
    assert seq_markers[1].findtext("name").startswith("[AI-Eleme]")
    assert seq_markers[1].findtext("comment") == "retake: duplicate intro"


def test_shorts_render_secondary_speech_track_mapping_and_dedup(tmp_path: Path) -> None:
    from core.shorts_ai import SelectedShortClip
    from core.shorts_render import render_short_video

    captured_cmds: list[list[str]] = []

    def _fake_run(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        captured_cmds.append(list(cmd))
        (work_dir / "out_final.mp4").write_bytes(b"mp4")

    src = tmp_path / "src3.mp4"
    src.write_bytes(b"v")
    clip = SelectedShortClip("00:00:00", "00:00:10", 0.0, 10.0, "T", "D", "R")

    with (
        mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_fake_run),
    ):
        # 1) With secondary_speech_track=2 -> mixes 3 streams [0:a:1][0:a:0][0:a:2]
        render_short_video(
            source_video=src,
            clip=clip,
            ass_subtitle_path=tmp_path / "missing.ass",
            output_mp4_path=tmp_path / "out_3ch.mp4",
            burn_subtitles=False,
            audio_stream_indices=[1, 0],
            secondary_speech_track=2,
        )
        # 2) With secondary_speech_track=None -> mixes only 2 streams [0:a:1][0:a:0]
        render_short_video(
            source_video=src,
            clip=clip,
            ass_subtitle_path=tmp_path / "missing.ass",
            output_mp4_path=tmp_path / "out_2ch.mp4",
            burn_subtitles=False,
            audio_stream_indices=[1, 0],
            secondary_speech_track=None,
        )
        # 3) Collision secondary_speech_track=0 (same as mic) -> safely ignored (still 2 inputs)
        render_short_video(
            source_video=src,
            clip=clip,
            ass_subtitle_path=tmp_path / "missing.ass",
            output_mp4_path=tmp_path / "out_dup.mp4",
            burn_subtitles=False,
            audio_stream_indices=[1, 0],
            secondary_speech_track=0,
        )

    fc_3ch = captured_cmds[0][captured_cmds[0].index("-filter_complex") + 1]
    assert (
        "[0:a:1][0:a:0][0:a:2]amix=inputs=3:duration=longest:dropout_transition=0:normalize=0,"
        "alimiter=limit=0.95,loudnorm=I=-14:TP=-1.0:LRA=11[aout]"
    ) in fc_3ch
    assert "sidechaincompress" not in fc_3ch
    assert "[aout]" in captured_cmds[0]

    fc_2ch = captured_cmds[1][captured_cmds[1].index("-filter_complex") + 1]
    assert "[0:a:1][0:a:0]amix=inputs=2:" in fc_2ch
    assert "loudnorm=I=-14:TP=-1.0:LRA=11" in fc_2ch
    assert "[0:a:2]" not in fc_2ch

    fc_dup = captured_cmds[2][captured_cmds[2].index("-filter_complex") + 1]
    assert "[0:a:1][0:a:0]amix=inputs=2:" in fc_dup
    assert "loudnorm=I=-14:TP=-1.0:LRA=11" in fc_dup


def test_shorts_nle_xml_exports_third_discord_audio_track(tmp_path: Path) -> None:
    from core.shorts_ai import SelectedShortClip
    from core.shorts_montage import build_short_nle_plan
    from exporters import detect_auxiliary_audio_tracks

    video = tmp_path / "shorts_3ch.mp4"
    video.write_bytes(b"v")
    media_3 = {
        "width": 1920,
        "height": 1080,
        "fps_num": 60,
        "fps_den": 1,
        "fps_float": 60.0,
        "total_frames": 3600,
        "duration_sec": 60.0,
        "audio_sources": 3,
        "audio_channels": 2,
        "audio_rate": 48000,
        "ses_kanallari": [
            {"akis_indeksi": 0, "kanal_no": 1, "ad": "Mic", "channels": 1, "sample_rate": 48000, "bit_rate": 128000},
            {"akis_indeksi": 1, "kanal_no": 2, "ad": "Game", "channels": 2, "sample_rate": 48000, "bit_rate": 192000},
            {"akis_indeksi": 2, "kanal_no": 3, "ad": "Discord", "channels": 2, "sample_rate": 48000, "bit_rate": 128000},
        ],
    }
    tracks = {
        "mikrofon_kanal_no": 1,
        "oyun_kanal_no": 2,
        "ikincil_konusma_kanal_no": 3,
        "miks_kanal_no": None,
        "kanallar": media_3["ses_kanallari"],
    }
    clip = SelectedShortClip("00:00:05", "00:00:45", 5.0, 45.0, "Squad Moment", "Desc", "Reason")
    plan = build_short_nle_plan(video, clip, tracks)
    assert plan["ses_kanallari"]["ikincil_konusma_kanal_no"] == 3

    with mock.patch("exporters.volumedetect_stream", side_effect=[(-18.0, -1.0), (-28.0, -6.0)]):
        aux = detect_auxiliary_audio_tracks(video, media_3["ses_kanallari"], plan["ses_kanallari"])
    assert [a["etiket_adi"] for a in aux] == ["Oyun", "Discord"]

    wav2 = tmp_path / "game.wav"
    wav3 = tmp_path / "discord.wav"
    wav2.write_bytes(b"0" * 2048)
    wav3.write_bytes(b"0" * 2048)
    exported_aux = [
        {
            "asset_id": "r3",
            "file_id": "file-aux-1",
            "lane": -1,
            "wav_path": wav2,
            "fcpxml_uri": path_to_fcpxml_uri(wav2),
            "premiere_uri": path_to_premiere_uri(wav2),
            "channels": 2,
            "sample_rate": 48000,
            "kanal_no": 2,
            "etiket_adi": "Oyun",
            "audio_role": "effects",
        },
        {
            "asset_id": "r4",
            "file_id": "file-aux-2",
            "lane": -2,
            "wav_path": wav3,
            "fcpxml_uri": path_to_fcpxml_uri(wav3),
            "premiere_uri": path_to_premiere_uri(wav3),
            "channels": 2,
            "sample_rate": 48000,
            "kanal_no": 3,
            "etiket_adi": "Discord",
            "audio_role": "dialogue",
        },
    ]

    out_dv = tmp_path / "short_3ch.fcpxml"
    with (
        mock.patch("exporters.davinci_fcpxml.probe_timeline_media", return_value=media_3),
        mock.patch("exporters.davinci_fcpxml.detect_auxiliary_audio_tracks", return_value=aux),
        mock.patch("exporters.davinci_fcpxml.export_auxiliary_wavs", return_value=exported_aux),
    ):
        _, meta_dv = export_davinci_fcpxml(plan, out_dv, vertical_9x16=True)
    assert meta_dv["connected_audio_clips"] == 2
    dv_root = ET.fromstring(out_dv.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    lanes = [el.attrib["lane"] for el in dv_root.findall(".//spine/asset-clip/asset-clip")]
    assert lanes == ["-1", "-2"]

    out_pr = tmp_path / "short_3ch.xml"
    with (
        mock.patch("exporters.premiere_xml.probe_timeline_media", return_value=media_3),
        mock.patch("exporters.premiere_xml.detect_auxiliary_audio_tracks", return_value=aux),
        mock.patch("exporters.premiere_xml.export_auxiliary_wavs", return_value=exported_aux),
    ):
        _, meta_pr = export_premiere_xml(plan, out_pr, vertical_9x16=True)
    assert meta_pr["audio_tracks"] == 3
    pr_root = ET.fromstring(out_pr.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    assert [t.attrib["MZ.TrackName"] for t in pr_root.findall("sequence/media/audio/track")] == [
        "Mikrofon",
        "Oyun",
        "Discord",
    ]


def test_shorts_render_loudnorm_single_multi_and_montage_no_ducking(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from core.shorts_ai import SelectedShortClip
    from core.shorts_render import SHORTS_LOUDNORM_FILTER, render_montage_video, render_short_video
    from core.smart_reframe import ReframeShot

    captured: list[list[str]] = []

    def _fake_run(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        captured.append(list(cmd))
        if label.startswith("seg_"):
            (work_dir / label).write_bytes(b"seg")
        else:
            (work_dir / "out_final.mp4").write_bytes(b"mp4")

    src = tmp_path / "src.mp4"
    src.write_bytes(b"v")
    clip = SelectedShortClip("00:00:00", "00:00:10", 0.0, 10.0, "T", "D", "R")

    with (
        mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_fake_run),
    ):
        # 1) Story single audio stream (center)
        render_short_video(
            src, clip, tmp_path / "none.ass", tmp_path / "s1.mp4",
            burn_subtitles=False, audio_stream_indices=[0],
        )
        # 2) Story single audio stream (screen_fit filter_complex branch)
        render_short_video(
            src, clip, tmp_path / "none.ass", tmp_path / "s2.mp4",
            burn_subtitles=False, audio_stream_indices=[0],
            reframe_shots=[ReframeShot(0.0, 10.0, 0.5, "screen_fit")],
        )
        # 3) Story fallback (no explicit stream indices)
        render_short_video(
            src, clip, tmp_path / "none.ass", tmp_path / "s3.mp4",
            burn_subtitles=False, audio_stream_indices=[],
        )
        # 4) Montage 2 streams + 1 stream
        hit = SimpleNamespace(start_sec=5.0, end_sec=9.0)
        render_montage_video(src, [hit], tmp_path / "m2.mp4", audio_stream_indices=[0, 1])
        render_montage_video(src, [hit], tmp_path / "m1.mp4", audio_stream_indices=[0])

    # Every encode command (excluding concat -c copy) must carry loudnorm=-14 LUFS and zero sidechaincompress
    encode_cmds = [c for c in captured if "-c:a" in c]
    assert len(encode_cmds) == 5
    for cmd in encode_cmds:
        joined = " ".join(cmd)
        assert SHORTS_LOUDNORM_FILTER in joined
        assert "sidechaincompress" not in joined


def test_export_auxiliary_wavs_trimmed_range_and_prefix(tmp_path: Path) -> None:
    vid = tmp_path / "long_recording.mov"
    vid.write_bytes(b"v")
    captured_cmds: list[list[str]] = []

    def _fake_popen(cmd, stdout=None, stderr=None, creationflags=0):
        captured_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"RIFF" + b"0" * 2048)
        proc = mock.MagicMock()
        proc.poll.return_value = 0
        proc.returncode = 0
        return proc

    aux_tracks = [
        {
            "akis_indeksi": 1,
            "kanal_no": 2,
            "rol_dosya": "mikrofon",
            "etiket_adi": "Mikrofon",
            "audio_role": "dialogue",
            "channels": 1,
        }
    ]
    with (
        mock.patch("exporters.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("exporters.subprocess.Popen", side_effect=_fake_popen),
        mock.patch("exporters.wait_proc_cancellable", return_value=0),
    ):
        res = export_auxiliary_wavs(
            video_path=vid,
            aux_tracks=aux_tracks,
            output_dir=tmp_path / "out",
            exact_duration_sec=42.5,
            reuse_wav=False,
            trim_start_sec=120.0,
            filename_prefix="long_recording_shorts_01",
        )

    assert len(res) == 1
    assert res[0]["wav_path"].name == "long_recording_shorts_01_track2_mikrofon.wav"
    cmd = captured_cmds[0]
    ss_idx = cmd.index("-ss")
    i_idx = cmd.index("-i")
    t_idx = cmd.index("-t")
    assert ss_idx < i_idx
    assert cmd[ss_idx + 1] == "120.000000"
    assert cmd[t_idx + 1] == "42.500000"


def test_trimmed_aux_wav_fcpxml_and_premiere_timing_single_multishot_montage_and_ntsc(
    tmp_path: Path,
) -> None:
    video = tmp_path / "two_hour_stream.mov"
    video.write_bytes(b"v")

    def _long_media(fps_num: int = 60, fps_den: int = 1, dur_sec: float = 3600.0) -> dict:
        fps_f = fps_num / fps_den
        return {
            "width": 1920,
            "height": 1080,
            "fps_num": fps_num,
            "fps_den": fps_den,
            "fps_float": fps_f,
            "total_frames": int(round(dur_sec * fps_f)),
            "duration_sec": dur_sec,
            "audio_sources": 2,
            "audio_channels": 2,
            "audio_rate": 48000,
            "ses_kanallari": [
                {"akis_indeksi": 0, "kanal_no": 1, "ad": "Game", "channels": 2, "sample_rate": 48000, "bit_rate": 192000},
                {"akis_indeksi": 1, "kanal_no": 2, "ad": "Mic", "channels": 1, "sample_rate": 48000, "bit_rate": 128000},
            ],
        }

    # --- Case 1: Single-clip Short [120.0s .. 162.5s] @ 60fps in a 1-hour video ---
    plan_single = {
        "video_yolu": str(video),
        "ses_kanallari": {"mikrofon_kanal_no": 2, "oyun_kanal_no": 1, "miks_kanal_no": None},
        "klipler": [{"start_sec": 120.0, "end_sec": 162.5, "etiket": "Anlatim", "sebep": "Short #1"}],
    }
    captured_wav_calls: list[dict] = []

    def _spy_export_wavs(**kwargs):
        captured_wav_calls.append(dict(kwargs))
        return _mock_aux(tmp_path)

    dv_single = tmp_path / "short_01.fcpxml"
    with (
        mock.patch("exporters.davinci_fcpxml.probe_timeline_media", return_value=_long_media(60, 1)),
        mock.patch("exporters.davinci_fcpxml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.davinci_fcpxml.export_auxiliary_wavs", side_effect=_spy_export_wavs),
    ):
        export_davinci_fcpxml(plan_single, dv_single, vertical_9x16=True, trim_aux_wav=True)

    assert captured_wav_calls[-1]["trim_start_sec"] == pytest.approx(120.0)
    assert captured_wav_calls[-1]["exact_duration_sec"] == pytest.approx(42.5)
    assert captured_wav_calls[-1]["filename_prefix"] == "short_01"
    assert captured_wav_calls[-1]["reuse_wav"] is False

    dv_root = ET.fromstring(dv_single.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    aux_asset = dv_root.find("./resources/asset[@id='r3']")
    assert aux_asset is not None and aux_asset.attrib["duration"] == "2550/60s"
    sp_c0 = dv_root.find(".//spine/asset-clip")
    assert sp_c0 is not None and sp_c0.attrib["start"] == "7200/60s" and sp_c0.attrib["duration"] == "2550/60s"
    au_c0 = sp_c0.find("asset-clip[@lane='-1']")
    assert au_c0 is not None
    assert au_c0.attrib["offset"] == "7200/60s"   # == parent.start
    assert au_c0.attrib["start"] == "0s"          # local 0s inside trimmed WAV!
    assert au_c0.attrib["duration"] == "2550/60s" # == parent.duration

    pr_single = tmp_path / "short_01.xml"
    with (
        mock.patch("exporters.premiere_xml.probe_timeline_media", return_value=_long_media(60, 1)),
        mock.patch("exporters.premiere_xml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.premiere_xml.export_auxiliary_wavs", side_effect=_spy_export_wavs),
    ):
        export_premiere_xml(plan_single, pr_single, vertical_9x16=True, trim_aux_wav=True)

    pr_root = ET.fromstring(pr_single.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    a2_clip = pr_root.find("sequence/media/audio/track[2]/clipitem[1]")
    assert a2_clip is not None
    assert a2_clip.findtext("duration") == "2550"
    assert a2_clip.findtext("file/duration") == "2550"
    assert a2_clip.findtext("start") == "0"
    assert a2_clip.findtext("end") == "2550"
    assert a2_clip.findtext("in") == "0"
    assert a2_clip.findtext("out") == "2550"

    # --- Case 2: Multi-shot Podcast/Split-Facecam Short [120..132], [132..148], [148..162.5] ---
    plan_multi = {
        "video_yolu": str(video),
        "ses_kanallari": {"mikrofon_kanal_no": 2, "oyun_kanal_no": 1, "miks_kanal_no": None},
        "klipler": [
            {"start_sec": 120.0, "end_sec": 132.0, "etiket": "Anlatim", "sebep": "Shot 1"},
            {"start_sec": 132.0, "end_sec": 148.0, "etiket": "Anlatim", "sebep": "Shot 2"},
            {"start_sec": 148.0, "end_sec": 162.5, "etiket": "Anlatim", "sebep": "Shot 3"},
        ],
    }
    dv_multi = tmp_path / "short_multi.fcpxml"
    pr_multi = tmp_path / "short_multi.xml"
    with (
        mock.patch("exporters.davinci_fcpxml.probe_timeline_media", return_value=_long_media(60, 1)),
        mock.patch("exporters.davinci_fcpxml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.davinci_fcpxml.export_auxiliary_wavs", return_value=_mock_aux(tmp_path)),
    ):
        export_davinci_fcpxml(plan_multi, dv_multi, vertical_9x16=True, trim_aux_wav=True)
    with (
        mock.patch("exporters.premiere_xml.probe_timeline_media", return_value=_long_media(60, 1)),
        mock.patch("exporters.premiere_xml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.premiere_xml.export_auxiliary_wavs", return_value=_mock_aux(tmp_path)),
    ):
        export_premiere_xml(plan_multi, pr_multi, vertical_9x16=True, trim_aux_wav=True)

    dv_mroot = ET.fromstring(dv_multi.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    dv_mclips = dv_mroot.findall(".//spine/asset-clip")
    expected_local_starts = ["0s", "720/60s", "1680/60s"]
    for sp, exp_ls in zip(dv_mclips, expected_local_starts):
        au = sp.find("asset-clip[@lane='-1']")
        assert au is not None
        assert au.attrib["offset"] == sp.attrib["start"]
        assert au.attrib["start"] == exp_ls
        assert au.attrib["duration"] == sp.attrib["duration"]

    pr_mroot = ET.fromstring(pr_multi.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    a2_mclips = pr_mroot.findall("sequence/media/audio/track[2]/clipitem")
    assert [(c.findtext("in"), c.findtext("out")) for c in a2_mclips] == [
        ("0", "720"),
        ("720", "1680"),
        ("1680", "2550"),
    ]

    # --- Case 3: Non-contiguous Action Montage hits @ NTSC 30000/1001 + Case 4: start_sec=0.0 boundary ---
    plan_ntsc_montage = {
        "video_yolu": str(video),
        "ses_kanallari": {"mikrofon_kanal_no": 2, "oyun_kanal_no": 1, "miks_kanal_no": None},
        "klipler": [
            {"start_sec": 300.0, "end_sec": 308.0, "etiket": "Aksiyon", "sebep": "Hit 1"},
            {"start_sec": 340.0, "end_sec": 347.0, "etiket": "Aksiyon", "sebep": "Hit 2"},
        ],
    }
    fps_ntsc = 30000 / 1001
    f1_s, f1_e = int(round(300.0 * fps_ntsc)), int(round(308.0 * fps_ntsc))
    f2_s, f2_e = int(round(340.0 * fps_ntsc)), int(round(347.0 * fps_ntsc))
    trim_span = f2_e - f1_s

    pr_ntsc = tmp_path / "montage_ntsc.xml"
    with (
        mock.patch("exporters.premiere_xml.probe_timeline_media", return_value=_long_media(30000, 1001)),
        mock.patch("exporters.premiere_xml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.premiere_xml.export_auxiliary_wavs", return_value=_mock_aux(tmp_path)),
    ):
        export_premiere_xml(plan_ntsc_montage, pr_ntsc, vertical_9x16=True, trim_aux_wav=True)

    ntsc_root = ET.fromstring(pr_ntsc.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    ntsc_a2 = ntsc_root.findall("sequence/media/audio/track[2]/clipitem")
    assert ntsc_a2[0].findtext("file/duration") == str(trim_span)
    assert (ntsc_a2[0].findtext("in"), ntsc_a2[0].findtext("out")) == ("0", str(f1_e - f1_s))
    assert (ntsc_a2[1].findtext("in"), ntsc_a2[1].findtext("out")) == (str(f2_s - f1_s), str(f2_e - f1_s))

    # Boundary start_sec=0.0 still trims 1-hour tail down to 35s (2100 frames)
    plan_zero = {
        "video_yolu": str(video),
        "ses_kanallari": {"mikrofon_kanal_no": 2, "oyun_kanal_no": 1, "miks_kanal_no": None},
        "klipler": [{"start_sec": 0.0, "end_sec": 35.0, "etiket": "Anlatim", "sebep": "Intro short"}],
    }
    dv_zero = tmp_path / "short_zero.fcpxml"
    with (
        mock.patch("exporters.davinci_fcpxml.probe_timeline_media", return_value=_long_media(60, 1)),
        mock.patch("exporters.davinci_fcpxml.detect_auxiliary_audio_tracks", return_value=[]),
        mock.patch("exporters.davinci_fcpxml.export_auxiliary_wavs", return_value=_mock_aux(tmp_path)),
    ):
        export_davinci_fcpxml(plan_zero, dv_zero, vertical_9x16=True, trim_aux_wav=True)
    zero_root = ET.fromstring(dv_zero.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    assert zero_root.find("./resources/asset[@id='r3']").attrib["duration"] == "2100/60s"
    zero_au = zero_root.find(".//spine/asset-clip/asset-clip[@lane='-1']")
    assert zero_au.attrib["offset"] == "0s" and zero_au.attrib["start"] == "0s" and zero_au.attrib["duration"] == "2100/60s"


def test_posix_xml_uris_have_no_double_slash_and_utf8_encode() -> None:
    from pathlib import PurePosixPath

    posix_video = PurePosixPath("/home/user/kayıt/test video.mp4")

    pr_uri = path_to_premiere_uri(posix_video)  # type: ignore[arg-type]
    dv_uri = path_to_fcpxml_uri(posix_video)  # type: ignore[arg-type]

    assert pr_uri == "file://localhost/home/user/kay%C4%B1t/test%20video.mp4"
    assert "file://localhost//" not in pr_uri

    assert dv_uri == "file:///home/user/kay%C4%B1t/test%20video.mp4"
    assert "file:////" not in dv_uri
