from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from unittest import mock
import xml.etree.ElementTree as ET

import pytest

import core.logging_utils as log_utils
from core.cancellation import OperationCancelled, ProcessController
from core.media_info import (
    ClipMeta,
    get_default_timeline_format,
    probe_clip_metadata,
    sanitize_project_name,
    sort_clips_by_creation_time,
    sort_clips_by_filename,
    suggest_multiclip_project_name,
)
from core.pipeline import (
    MultiClipRoughCutConfig,
    apply_silent_broll_policy,
    run_multi_clip_rough_cut_pipeline,
)
from core.rough_cut import analyze_video_for_rough_cut, build_analysis_cache_path, build_rough_cut_plan
from exporters import (
    MultiClipTimelineEntry,
    export_multiclip_davinci_fcpxml,
    export_multiclip_premiere_xml,
    path_to_fcpxml_uri,
    path_to_premiere_uri,
)


def _parse_fcpxml_seconds(val: str) -> Fraction:
    clean = val.strip().rstrip("s")
    if "/" in clean:
        n_s, d_s = clean.split("/", 1)
        return Fraction(int(n_s), int(d_s))
    return Fraction(int(clean), 1)


def test_clip_meta_probe_sorting_and_default_timeline_format(tmp_path: Path) -> None:
    # 1) probe_clip_metadata: ISO-8601 creation_time tag + VFR detection + mtime fallback
    vid_meta = tmp_path / "cam_clip.mp4"
    vid_meta.write_bytes(b"v")
    raw_with_tag = {
        "format": {
            "duration": "42.500",
            "tags": {"creation_time": "2026-08-12T10:15:30.000000Z"},
        },
        "streams": [
            {
                "codec_type": "video",
                "width": 3840,
                "height": 2160,
                "r_frame_rate": "60/1",
                "avg_frame_rate": "60/1",
            },
            {"codec_type": "audio"},
            {"codec_type": "audio"},
        ],
    }
    with mock.patch("core.media_info._run_ffprobe_raw", return_value=raw_with_tag):
        cm_tagged = probe_clip_metadata(vid_meta)

    assert cm_tagged.width == 3840 and cm_tagged.height == 2160
    assert cm_tagged.fps == 60.0 and (cm_tagged.fps_num, cm_tagged.fps_den) == (60, 1)
    assert cm_tagged.audio_track_count == 2
    assert cm_tagged.creation_time_source == "metadata"
    assert cm_tagged.creation_time == datetime(2026, 8, 12, 10, 15, 30, tzinfo=timezone.utc)
    assert cm_tagged.is_vfr is False

    raw_vfr_no_tag = {
        "format": {"duration": "15.0"},
        "streams": [
            {
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "30/1",
                "avg_frame_rate": "26500/1000",
            },
            {"codec_type": "audio"},
        ],
    }
    with mock.patch("core.media_info._run_ffprobe_raw", return_value=raw_vfr_no_tag):
        cm_vfr = probe_clip_metadata(vid_meta)
    assert cm_vfr.creation_time_source == "mtime"
    assert cm_vfr.is_vfr is True

    # 2) Natural filename sort ('clip_2.mp4' < 'clip_10.mp4') & creation_time sort with tie-break
    t_early = datetime(2026, 8, 12, 9, 0, 10, tzinfo=timezone.utc)
    t_same_a = datetime(2026, 8, 12, 9, 5, 22, 100000, tzinfo=timezone.utc)
    t_same_b = datetime(2026, 8, 12, 9, 5, 22, 850000, tzinfo=timezone.utc)

    c10 = ClipMeta(tmp_path / "clip_10.mp4", "clip_10.mp4", 10.0, 1920, 1080, 30.0, 30, 1, 1, t_same_a, "metadata")
    c2 = ClipMeta(tmp_path / "clip_2.mp4", "clip_2.mp4", 12.0, 3840, 2160, 60.0, 60, 1, 2, t_same_b, "metadata")
    c1 = ClipMeta(tmp_path / "clip_1.mp4", "clip_1.mp4", 8.0, 1920, 1080, 60.0, 60, 1, 1, t_early, "metadata")

    by_name = sort_clips_by_filename([c10, c2, c1])
    assert [c.filename for c in by_name] == ["clip_1.mp4", "clip_2.mp4", "clip_10.mp4"]

    # Same-second timestamps (09:05:22) deterministically tie-break by natural filename (clip_2 < clip_10)
    by_time = sort_clips_by_creation_time([c10, c2, c1])
    assert [c.filename for c in by_time] == ["clip_1.mp4", "clip_2.mp4", "clip_10.mp4"]

    # 3) Default timeline format comes from the 1st clip in the list
    fmt = get_default_timeline_format([c2, c10, c1])
    assert fmt.width == 3840 and fmt.height == 2160 and fmt.fps == 60.0
    assert fmt["width"] == 3840 and fmt["fps_num"] == 60


def test_multiclip_davinci_and_premiere_mixed_fps_resolutions_and_audio(tmp_path: Path) -> None:
    c_4k60 = tmp_path / "cam_4k60.mp4"
    c_1080p30 = tmp_path / "phone_1080p30.mp4"
    c_1080p60 = tmp_path / "obs_1080p60.mp4"
    mic_wav = tmp_path / "obs_mic.wav"
    for f in (c_4k60, c_1080p30, c_1080p60, mic_wav):
        f.write_bytes(b"0" * 128)

    entries = [
        # Clip 1: 4K 60fps, single audio track (2 segments: 4.0s + 3.0s)
        MultiClipTimelineEntry(
            video_path=c_4k60,
            width=3840,
            height=2160,
            fps_num=60,
            fps_den=1,
            duration_sec=30.0,
            audio_track_count=1,
            segments=[
                {"start_sec": 1.0, "end_sec": 5.0, "etiket": "Anlatim", "sebep": "Intro"},
                {"start_sec": 10.0, "end_sec": 13.0, "etiket": "Aksiyon", "sebep": "Walk"},
            ],
            aux_wavs=[],
        ),
        # Clip 2: 1080p 30fps, single audio track (1 segment: 5.0s)
        MultiClipTimelineEntry(
            video_path=c_1080p30,
            width=1920,
            height=1080,
            fps_num=30,
            fps_den=1,
            duration_sec=25.0,
            audio_track_count=1,
            segments=[
                {"start_sec": 2.0, "end_sec": 7.0, "etiket": "Anlatim", "sebep": "Phone shot"},
            ],
            aux_wavs=[],
        ),
        # Clip 3: 1080p 60fps, 2 audio tracks (embedded Game + synced Mic WAV, 1 segment: 6.0s)
        MultiClipTimelineEntry(
            video_path=c_1080p60,
            width=1920,
            height=1080,
            fps_num=60,
            fps_den=1,
            duration_sec=40.0,
            audio_track_count=2,
            segments=[
                {"start_sec": 4.0, "end_sec": 10.0, "etiket": "Anlatim", "sebep": "Outro"},
            ],
            aux_wavs=[
                {
                    "wav_path": mic_wav,
                    "fcpxml_uri": path_to_fcpxml_uri(mic_wav),
                    "premiere_uri": path_to_premiere_uri(mic_wav),
                    "channels": 1,
                    "sample_rate": 48000,
                    "etiket_adi": "Mikrofon",
                    "audio_role": "dialogue",
                }
            ],
        ),
    ]

    # --- DaVinci Resolve FCPXML v1.9 ---
    fcpxml_target = tmp_path / "vlog_davinci.fcpxml"
    dv_path, dv_meta = export_multiclip_davinci_fcpxml(
        clip_entries=entries,
        output_fcpxml_path=fcpxml_target,
        timeline_width=3840,
        timeline_height=2160,
        timeline_fps=60.0,
    )
    assert dv_path == fcpxml_target
    assert dv_meta["asset_count"] == 3
    assert dv_meta["clip_count"] == 4
    assert dv_meta["total_duration_sec"] == pytest.approx(18.0)

    dv_root = ET.fromstring(dv_path.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    video_assets = [
        el for el in dv_root.findall("./resources/asset") if el.attrib.get("hasVideo") == "1"
    ]
    assert len(video_assets) == 3

    spine_clips = dv_root.findall(".//spine/asset-clip")
    assert len(spine_clips) == 4
    # Contiguous gapless offsets on spine: offset[i+1] == offset[i] + duration[i]
    expected_cursor = Fraction(0, 1)
    for sc in spine_clips:
        off = _parse_fcpxml_seconds(sc.attrib["offset"])
        dur = _parse_fcpxml_seconds(sc.attrib["duration"])
        assert off == expected_cursor
        assert dur > 0
        expected_cursor += dur
    assert float(expected_cursor) == pytest.approx(18.0)
    # 4th clip (2-track clip) has synced lane="-1" connected audio WAV preceding <marker>
    last_children = list(spine_clips[3])
    assert last_children[0].tag == "asset-clip" and last_children[0].attrib["lane"] == "-1"
    assert last_children[0].attrib["offset"] == spine_clips[3].attrib["start"]
    assert last_children[0].attrib["duration"] == spine_clips[3].attrib["duration"]

    # Overwrite protection: exporting again to same path creates vlog_davinci_2.fcpxml
    dv_path_2, _ = export_multiclip_davinci_fcpxml(
        clip_entries=entries,
        output_fcpxml_path=fcpxml_target,
        timeline_width=3840,
        timeline_height=2160,
        timeline_fps=60.0,
    )
    assert dv_path_2 == tmp_path / "vlog_davinci_2.fcpxml"

    # Duplicate source file in clip_entries reuses existing asset cleanly without ID collision
    dup_path, dup_meta = export_multiclip_davinci_fcpxml(
        clip_entries=[entries[0], entries[0]],
        output_fcpxml_path=tmp_path / "dup.fcpxml",
    )
    assert dup_meta["asset_count"] == 1 and dup_meta["clip_count"] == 4
    ET.fromstring(dup_path.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])

    # --- Adobe Premiere Pro XMEML v5 ---
    pr_target = tmp_path / "vlog_premiere.xml"
    pr_path, pr_meta = export_multiclip_premiere_xml(
        clip_entries=entries,
        output_xml_path=pr_target,
        timeline_width=3840,
        timeline_height=2160,
        timeline_fps=60.0,
    )
    assert pr_path == pr_target
    assert pr_meta["asset_count"] == 3
    assert pr_meta["clip_count"] == 4
    assert pr_meta["audio_tracks"] == 2  # A1 primary + A2 aux WAV (only on clip 3)
    assert pr_meta["total_frames"] == int(18.0 * 60)

    pr_root = ET.fromstring(pr_path.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    v1_items = pr_root.findall("sequence/media/video/track[1]/clipitem")
    assert len(v1_items) == 4
    file_ids = {
        el.find("file").attrib["id"]
        for el in v1_items
        if el.find("file") is not None
    }
    assert len(file_ids) == 3

    cursor_f = 0
    for ci in v1_items:
        s_f = int(ci.findtext("start") or "0")
        e_f = int(ci.findtext("end") or "0")
        assert s_f == cursor_f and e_f > s_f
        cursor_f = e_f
    assert cursor_f == 1080
    # A2 track has ONLY 1 clipitem (for Clip 3, segment 4), aligned to Clip 3's timeline start/end
    a2_items = pr_root.findall("sequence/media/audio/track[2]/clipitem")
    assert len(a2_items) == 1
    assert a2_items[0].findtext("start") == v1_items[3].findtext("start")
    assert a2_items[0].findtext("end") == v1_items[3].findtext("end")


def test_run_multi_clip_rough_cut_pipeline_cache_empty_skip_and_cancel(tmp_path: Path) -> None:
    clip1 = tmp_path / "part1.mp4"
    clip2 = tmp_path / "part2_silent.mp4"
    clip3 = tmp_path / "part3.mp4"
    clip1.write_bytes(b"aaaa")
    clip2.write_bytes(b"bbbbbbbb")
    clip3.write_bytes(b"cccccccccccc")

    # Distinct per-clip analysis cache keys
    with mock.patch("core.rough_cut.CACHE_DIR", tmp_path / "cache"):
        k1 = build_analysis_cache_path(clip1, 1, 1, "tr", "large-v3")
        k2 = build_analysis_cache_path(clip2, 1, 1, "tr", "large-v3")
        k3 = build_analysis_cache_path(clip3, 1, 1, "tr", "large-v3")
    assert len({k1, k2, k3}) == 3

    def _fake_analyze(video_path: Path, **kwargs):
        dur = 20.0
        return (
            tmp_path / f"{video_path.stem}_a.json",
            {
                "video_adi": video_path.name,
                "video_yolu": str(video_path),
                "video_bilgisi": {
                    "sure_sn": dur,
                    "genislik": 1920,
                    "yukseklik": 1080,
                    "fps": 60.0,
                    "fps_num": 60,
                    "fps_den": 1,
                },
                "ses_kanallari": {
                    "mikrofon_kanal_no": 1,
                    "oyun_kanal_no": 1,
                    "ikincil_konusma_kanal_no": None,
                    "miks_kanal_no": None,
                    "kanallar": [{"kanal_no": 1, "channels": 2, "sample_rate": 48000}],
                },
            },
        )

    def _fake_plan(analysis_data: dict, output_plan_path: Path, **kwargs):
        name = analysis_data["video_adi"]
        if "silent" in name:
            # 0 kept segments -> pipeline must skip cleanly without crashing
            return {"klipler": []}
        return {
            "klipler": [
                {
                    "klip_no": 1,
                    "start_sec": 2.0,
                    "end_sec": 8.0,
                    "sure_sn": 6.0,
                    "etiket": "Anlatim",
                    "sebep": f"Speech in {name}",
                    "kelime_sayisi": 10,
                    "aksiyon_pik_sayisi": 0,
                }
            ]
        }

    progress_events: list[dict] = []
    out_dir = tmp_path / "out_ok"
    cfg = MultiClipRoughCutConfig(
        clip_paths=[clip1, clip2, clip3],
        output_dir=out_dir,
        project_name="daily_vlog",
        editor_format="both",
        speech_lang="tr",
        broll_mode="skip",
    )

    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"),
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.pipeline.analyze_video_for_rough_cut", side_effect=_fake_analyze) as mock_an,
        mock.patch("core.pipeline.build_rough_cut_plan", side_effect=_fake_plan),
    ):
        res = run_multi_clip_rough_cut_pipeline(
            cfg,
            progress_callback=lambda pct, key, params: progress_events.append(
                {"pct": pct, "key": key, **params}
            ),
        )

    assert mock_an.call_count == 3
    assert res["total_clips"] == 3
    assert res["kept_clips"] == 2
    assert res["skipped_clips"] == ["part2_silent.mp4"]
    assert res["segment_count"] == 2
    assert res["cut_duration_sec"] == pytest.approx(12.0)
    assert set(res["files"]) == {"daily_vlog_davinci.fcpxml", "daily_vlog_premiere.xml"}
    assert (out_dir / "daily_vlog_davinci.fcpxml").is_file()
    assert (out_dir / "daily_vlog_premiere.xml").is_file()

    # Cancellation during 2nd clip -> 3rd clip must NOT run and NO XML must be written
    ctrl = ProcessController()
    cancel_out_dir = tmp_path / "out_cancelled"
    analyzed_names: list[str] = []

    def _analyze_then_cancel_on_second(video_path: Path, **kwargs):
        analyzed_names.append(video_path.name)
        res_pair = _fake_analyze(video_path, **kwargs)
        if len(analyzed_names) == 2:
            ctrl.cancel(stage="multi_rough_cut")
        return res_pair

    cancel_cfg = MultiClipRoughCutConfig(
        clip_paths=[clip1, clip2, clip3],
        output_dir=cancel_out_dir,
        project_name="cancelled_vlog",
        editor_format="both",
    )
    with (
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.pipeline.analyze_video_for_rough_cut", side_effect=_analyze_then_cancel_on_second),
        mock.patch("core.pipeline.build_rough_cut_plan", side_effect=_fake_plan),
        pytest.raises(OperationCancelled),
    ):
        run_multi_clip_rough_cut_pipeline(cancel_cfg, controller=ctrl)

    assert analyzed_names == ["part1.mp4", "part2_silent.mp4"]
    assert not cancel_out_dir.exists() or list(cancel_out_dir.iterdir()) == []


def test_suggest_multiclip_project_name_folder_vs_generic_and_mixed(tmp_path: Path) -> None:
    # 1) All clips in the same custom folder -> suggests that folder's name
    custom_dir = tmp_path / "Su30_Kayitlar"
    custom_dir.mkdir()
    p1 = custom_dir / "clip1.mp4"
    p2 = custom_dir / "clip2.mp4"
    assert suggest_multiclip_project_name([p1, p2], date_str="2026-12-27") == "Su30_Kayitlar"

    # 2) Generic system folders (EN & TR) -> date + clip count fallback
    for generic in ("Desktop", "Masaüstü", "Downloads", "İndirilenler", "Videos", "Videolar", "DCIM"):
        g_dir = tmp_path / generic
        g_dir.mkdir(exist_ok=True)
        got = suggest_multiclip_project_name(
            [g_dir / "a.mp4", g_dir / "b.mp4", g_dir / "c.mp4"],
            date_str="2026-12-27",
        )
        assert got == "2026-12-27_3clips", f"Failed generic folder guard for {generic}: got {got}"

    # 3) Clips from different folders -> date + clip count fallback
    dir_a = tmp_path / "Gun1"
    dir_b = tmp_path / "Gun2"
    dir_a.mkdir()
    dir_b.mkdir()
    assert (
        suggest_multiclip_project_name(
            [dir_a / "a.mp4", dir_b / "b.mp4", dir_a / "c.mp4", dir_b / "d.mp4"],
            date_str="2026-12-27",
        )
        == "2026-12-27_4clips"
    )


def test_sanitize_project_name_forbidden_chars_and_empty_fallback() -> None:
    assert sanitize_project_name('Su30: Uçuş? / *Part|1* <>"') == "Su30_Uçuş_Part_1"
    assert sanitize_project_name("My Vlog 2026") == "My Vlog 2026"
    assert sanitize_project_name("  ...Tokyo_Vlog...  ") == "Tokyo_Vlog"
    assert sanitize_project_name("   :::???***   ", fallback="2026-12-27_3clips") == "2026-12-27_3clips"
    assert sanitize_project_name("", fallback="2026-12-27_2clips") == "2026-12-27_2clips"
    assert sanitize_project_name("CON", fallback="safe_name") == "safe_name"


def test_multiclip_pipeline_output_filenames_and_xml_timeline_names(tmp_path: Path) -> None:
    proj_dir = tmp_path / "Su30_Kayitlar"
    proj_dir.mkdir()
    c1 = proj_dir / "2026-12-27 10-00-00.mkv"
    c2 = proj_dir / "2026-12-27 10-15-00.mkv"
    c1.write_bytes(b"a" * 32)
    c2.write_bytes(b"b" * 32)

    def _fake_analyze(video_path: Path, **kwargs):
        return (
            tmp_path / f"{video_path.stem}_a.json",
            {
                "video_adi": video_path.name,
                "video_yolu": str(video_path),
                "video_bilgisi": {
                    "sure_sn": 20.0,
                    "genislik": 1920,
                    "yukseklik": 1080,
                    "fps": 30.0,
                    "fps_num": 30,
                    "fps_den": 1,
                },
                "ses_kanallari": {
                    "mikrofon_kanal_no": 1,
                    "oyun_kanal_no": 1,
                    "ikincil_konusma_kanal_no": None,
                    "miks_kanal_no": None,
                    "kanallar": [{"kanal_no": 1, "channels": 2, "sample_rate": 48000}],
                },
            },
        )

    def _fake_plan(analysis_data: dict, output_plan_path: Path, **kwargs):
        return {
            "klipler": [
                {
                    "klip_no": 1,
                    "start_sec": 1.0,
                    "end_sec": 6.0,
                    "sure_sn": 5.0,
                    "etiket": "Anlatim",
                    "sebep": "Speech",
                    "kelime_sayisi": 8,
                    "aksiyon_pik_sayisi": 0,
                }
            ]
        }

    out_dir = tmp_path / "out_named"
    cfg = MultiClipRoughCutConfig(
        clip_paths=[c1, c2],
        output_dir=out_dir,
        project_name="Su30_Kayitlar",
        editor_format="both",
    )
    with (
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.pipeline.analyze_video_for_rough_cut", side_effect=_fake_analyze),
        mock.patch("core.pipeline.build_rough_cut_plan", side_effect=_fake_plan),
    ):
        res = run_multi_clip_rough_cut_pipeline(cfg)

    # Exact filenames without mandatory '_vlog' suffix
    assert set(res["files"]) == {"Su30_Kayitlar_davinci.fcpxml", "Su30_Kayitlar_premiere.xml"}
    dv_path = out_dir / "Su30_Kayitlar_davinci.fcpxml"
    pr_path = out_dir / "Su30_Kayitlar_premiere.xml"
    assert dv_path.is_file() and pr_path.is_file()

    # DaVinci <project name="..."> and Premiere <sequence><name>...</name> match project_name directly
    dv_root = ET.fromstring(dv_path.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    proj_el = dv_root.find(".//project")
    assert proj_el is not None and proj_el.attrib.get("name") == "Su30_Kayitlar"

    pr_root = ET.fromstring(pr_path.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    seq_name = pr_root.findtext("sequence/name")
    assert seq_name == "Su30_Kayitlar"


def test_multiclip_project_name_locale_keys_all_five_languages() -> None:
    import json

    locales_dir = Path(__file__).resolve().parent.parent / "locales"
    required = [
        "multiclip_lbl_project_name",
        "multiclip_project_name_placeholder",
        "multiclip_btn_order_format",
        "multiclip_summary_fmt",
    ]
    for lang in ("tr", "en", "de", "ru", "zh"):
        data = json.loads((locales_dir / f"{lang}.json").read_text(encoding="utf-8"))
        for key in required:
            assert key in data and isinstance(data[key], str) and data[key].strip(), (
                f"Missing or empty '{key}' in locales/{lang}.json"
            )
        assert "{project}" in data["multiclip_summary_fmt"]
        # Compact button text so it never clips on normal window width
        assert len(data["multiclip_btn_order_format"]) <= 20


def _fake_multiclip_analysis_entry(
    video_path: Path,
    duration_sec: float,
    has_audio: bool = True,
) -> dict:
    kanallar = [{"kanal_no": 1, "channels": 2, "sample_rate": 48000}] if has_audio else []
    return {
        "video_adi": video_path.name,
        "video_yolu": str(video_path),
        "video_bilgisi": {
            "sure_sn": duration_sec,
            "genislik": 1920,
            "yukseklik": 1080,
            "fps": 30.0,
            "fps_num": 30,
            "fps_den": 1,
        },
        "ses_kanallari": {
            "audio_present": has_audio,
            "mikrofon_kanal_no": 1,
            "oyun_kanal_no": 1,
            "ikincil_konusma_kanal_no": None,
            "miks_kanal_no": None,
            "kanallar": kanallar,
        },
        "transkript": {"kelimeler": []},
        "oyun_enerji": {"yuzdelikler": {}, "saniye_bazli": []},
    }


def test_broll_keep_short_keeps_8s_and_30s_active_and_skips_45s_long(tmp_path: Path) -> None:
    """1. keep_short (default): 8s and 30s silent B-Roll clips kept active [0, duration] in order;
    45s long silent clip skipped and logged.
    """
    assert MultiClipRoughCutConfig().broll_mode == "keep_short"
    assert MultiClipRoughCutConfig().broll_max_duration_sec == 30.0

    # Pure unit test of apply_silent_broll_policy
    d_8 = apply_silent_broll_policy([], clip_duration_sec=8.0, broll_mode="keep_short")
    d_30 = apply_silent_broll_policy([], clip_duration_sec=30.0, broll_mode="keep_short")
    d_45 = apply_silent_broll_policy([], clip_duration_sec=45.0, broll_mode="keep_short", clip_name="forgotten.mp4")

    assert d_8.action == "broll_kept_active" and d_8.is_broll is True
    assert d_8.segments[0]["start_sec"] == 0.0 and d_8.segments[0]["end_sec"] == 8.0
    assert d_8.segments[0]["disabled"] is False
    assert d_30.action == "broll_kept_active"
    assert d_30.segments[0]["end_sec"] == 30.0 and d_30.segments[0]["disabled"] is False
    assert d_45.action == "skipped_long_silent" and d_45.segments == []

    # Pipeline integration: A-Roll (10s->5s) -> B-Roll 8s -> B-Roll 30s -> Long Silent 45s -> A-Roll (12s->6s)
    aroll_1 = tmp_path / "01_aroll.mp4"
    broll_8 = tmp_path / "02_broll_8s.mp4"
    broll_30 = tmp_path / "03_broll_30s.mp4"
    long_45 = tmp_path / "04_forgotten_45s.mp4"
    aroll_2 = tmp_path / "05_aroll.mp4"
    for idx, f in enumerate((aroll_1, broll_8, broll_30, long_45, aroll_2), start=1):
        f.write_bytes(b"x" * (idx * 16))

    dur_map = {
        "01_aroll.mp4": 10.0,
        "02_broll_8s.mp4": 8.0,
        "03_broll_30s.mp4": 30.0,
        "04_forgotten_45s.mp4": 45.0,
        "05_aroll.mp4": 12.0,
    }

    def _fake_analyze(video_path: Path, **kw):
        return tmp_path / "a.json", _fake_multiclip_analysis_entry(video_path, dur_map[video_path.name])

    def _fake_plan(analysis_data: dict, output_plan_path: Path, **kw):
        name = analysis_data["video_adi"]
        if "aroll" in name:
            return {
                "klipler": [
                    {
                        "klip_no": 1,
                        "start_sec": 1.0,
                        "end_sec": 6.0 if name == "01_aroll.mp4" else 7.0,
                        "sure_sn": 5.0 if name == "01_aroll.mp4" else 6.0,
                        "etiket": "Anlatim",
                        "sebep": "Talk",
                        "kelime_sayisi": 12,
                        "aksiyon_pik_sayisi": 0,
                    }
                ]
            }
        # Simulate build_rough_cut_plan's single-clip silent fallback to prove Multi-Clip detects it cleanly
        dur = float(analysis_data["video_bilgisi"]["sure_sn"])
        return {
            "klipler": [
                {
                    "klip_no": 1,
                    "start_sec": 0.0,
                    "end_sec": dur,
                    "sure_sn": dur,
                    "etiket": "Kontrol",
                    "sebep": "No speech or action peaks detected; full clip retained for review.",
                    "kelime_sayisi": 0,
                    "aksiyon_pik_sayisi": 0,
                }
            ]
        }

    diag_log = tmp_path / "klipTakt.log"
    out_dir = tmp_path / "out_keep_short"
    cfg = MultiClipRoughCutConfig(
        clip_paths=[aroll_1, broll_8, broll_30, long_45, aroll_2],
        output_dir=out_dir,
        project_name="vlog_keep",
        editor_format="davinci",
    )
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", diag_log),
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.pipeline.analyze_video_for_rough_cut", side_effect=_fake_analyze),
        mock.patch("core.pipeline.build_rough_cut_plan", side_effect=_fake_plan),
    ):
        res = run_multi_clip_rough_cut_pipeline(cfg)

    assert res["kept_clips"] == 4
    assert res["broll_active_count"] == 2
    assert res["broll_active_sec"] == pytest.approx(38.0)
    assert res["broll_disabled_count"] == 0
    assert res["skipped_clips"] == ["04_forgotten_45s.mp4"]
    assert res["skipped_long_silent_clips"] == ["04_forgotten_45s.mp4"]
    assert res["cut_duration_sec"] == pytest.approx(5.0 + 8.0 + 30.0 + 6.0)

    log_txt = diag_log.read_text(encoding="utf-8")
    assert "multiclip_broll_skip_long file=04_forgotten_45s.mp4 duration_sec=45.00" in log_txt
    assert "multiclip_broll_summary mode=keep_short max_sec=30.0 active_kept=2 active_sec=38.00 disabled_kept=0" in log_txt
    assert "skipped_long_silent=1" in log_txt


def test_broll_disable_short_keeps_12s_disabled_and_skips_60s_long(tmp_path: Path) -> None:
    """2. disable_short: 12s silent B-Roll kept with disabled=True; 60s silent clip skipped."""
    d_12 = apply_silent_broll_policy([], clip_duration_sec=12.0, broll_mode="disable_short")
    d_60 = apply_silent_broll_policy([], clip_duration_sec=60.0, broll_mode="disable_short")

    assert d_12.action == "broll_kept_disabled"
    assert d_12.segments[0]["start_sec"] == 0.0 and d_12.segments[0]["end_sec"] == 12.0
    assert d_12.segments[0]["disabled"] is True
    assert d_60.action == "skipped_long_silent" and d_60.segments == []

    broll_12 = tmp_path / "broll_12.mp4"
    long_60 = tmp_path / "long_60.mp4"
    broll_12.write_bytes(b"12")
    long_60.write_bytes(b"6060")

    dur_map = {"broll_12.mp4": 12.0, "long_60.mp4": 60.0}
    diag_log = tmp_path / "klipTakt.log"
    cfg = MultiClipRoughCutConfig(
        clip_paths=[broll_12, long_60],
        output_dir=tmp_path / "out_dis",
        project_name="vlog_dis",
        editor_format="both",
        broll_mode="disable_short",
    )
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", diag_log),
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch(
            "core.pipeline.analyze_video_for_rough_cut",
            side_effect=lambda video_path, **kw: (
                tmp_path / "a.json",
                _fake_multiclip_analysis_entry(video_path, dur_map[video_path.name]),
            ),
        ),
        mock.patch("core.pipeline.build_rough_cut_plan", return_value={"klipler": []}),
    ):
        res = run_multi_clip_rough_cut_pipeline(cfg)

    assert res["kept_clips"] == 1
    assert res["broll_disabled_count"] == 1
    assert res["broll_disabled_sec"] == pytest.approx(12.0)
    assert res["skipped_clips"] == ["long_60.mp4"]
    log_txt = diag_log.read_text(encoding="utf-8")
    assert "multiclip_broll_summary mode=disable_short max_sec=30.0 active_kept=0 active_sec=0.00 disabled_kept=1 disabled_sec=12.00 skipped_long_silent=1" in log_txt


def test_broll_skip_mode_aroll_untouched_and_single_clip_isolated(tmp_path: Path) -> None:
    """3. skip mode drops silent clips; A-Roll segments are NEVER altered by any broll_mode;
    single-clip Rough Cut behavior & UI visibility remain strictly isolated.
    """
    aroll_segs = [
        {"klip_no": 1, "start_sec": 2.5, "end_sec": 9.0, "sure_sn": 6.5, "etiket": "Anlatim", "sebep": "Speech", "kelime_sayisi": 14, "aksiyon_pik_sayisi": 0},
        {"klip_no": 2, "start_sec": 18.0, "end_sec": 24.0, "sure_sn": 6.0, "etiket": "Anlatim", "sebep": "Speech2", "kelime_sayisi": 10, "aksiyon_pik_sayisi": 0},
    ]
    for mode in ("keep_short", "disable_short", "skip"):
        dec = apply_silent_broll_policy(aroll_segs, clip_duration_sec=45.0, broll_mode=mode)
        assert dec.action == "aroll_untouched"
        assert dec.is_broll is False
        assert dec.segments == aroll_segs

    d_skip = apply_silent_broll_policy([], clip_duration_sec=10.0, broll_mode="skip")
    assert d_skip.action == "skipped_policy" and d_skip.segments == []

    # Single-clip Rough Cut isolation: silent 45s video in single-clip build_rough_cut_plan STILL retains full clip
    single_silent = _fake_multiclip_analysis_entry(tmp_path / "single_45.mp4", 45.0)
    with mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"):
        single_plan = build_rough_cut_plan(single_silent, tmp_path / "single_plan.json")
    assert len(single_plan["klipler"]) == 1
    assert single_plan["klipler"][0]["end_sec"] == 45.0

    # UI visibility check: Silent B-Roll bar hidden in Single Video mode, shown ONLY in Multi-Clip Vlog mode
    try:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui import UserSettings
        from ui.app import KlipTaktWindow
    except ImportError:
        return

    app = QApplication.instance() or QApplication([])
    assert app is not None
    settings_file = tmp_path / "user_settings.json"
    with mock.patch("ui.SETTINGS_FILE", settings_file):
        UserSettings(ui_lang="tr").save()
        win = KlipTaktWindow()
        try:
            win.show()
            assert win.rough_mode == "single"
            assert win.box_rough_broll.isVisible() is False

            win._set_rough_mode("multi")
            assert win.box_rough_broll.isVisible() is True
            assert win.btns_rough_broll["keep_short"].property("active") == "true"

            win._set_multiclip_broll_mode("disable_short")
            assert win.settings.multiclip_broll_mode == "disable_short"
            assert UserSettings.load().multiclip_broll_mode == "disable_short"
            assert win.btns_rough_broll["disable_short"].property("active") == "true"

            win._set_rough_mode("single")
            assert win.box_rough_broll.isVisible() is False
        finally:
            win.close()


def test_video_only_no_audio_and_disabled_broll_fcpxml_and_premiere_xml(tmp_path: Path) -> None:
    """4. Video-only (0 audio streams) B-Roll safety in analyze_video_for_rough_cut +
    FCPXML v1.9 & Premiere XML export with both video-only active B-Roll and disabled=True B-Roll
    sandwiched between audio A-Roll clips with exact frame offsets and audio-video sync.
    """
    drone_clip = tmp_path / "02_drone_no_audio.mp4"
    drone_clip.write_bytes(b"drone_video_only")

    # (A) Verify analyze_video_for_rough_cut handles ses_akislari=[] without invoking FFmpeg or Whisper
    video_only_probe = {
        "video": {"sure_sn": 10.0, "genislik": 1920, "yukseklik": 1080, "fps": 30.0, "fps_num": 30, "fps_den": 1},
        "ses_akislari": [],
    }
    with (
        mock.patch("core.rough_cut.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.rough_cut.probe_media", return_value=video_only_probe),
        mock.patch("core.rough_cut.subprocess.Popen") as mock_popen,
        mock.patch("core.rough_cut.WhisperTranscriber") as mock_whisper,
    ):
        _, vo_analysis = analyze_video_for_rough_cut(drone_clip, use_cache=False)

    mock_popen.assert_not_called()
    mock_whisper.assert_not_called()
    assert vo_analysis["ses_kanallari"]["audio_present"] is False
    assert vo_analysis["ses_kanallari"]["kanallar"] == []

    # (B) Unified Timeline Export:
    # Clip 1: A-Roll with audio (5.0s: 2.0..7.0) -> frames 0..150 @ 30fps
    # Clip 2: Video-Only Drone B-Roll (10.0s: 0.0..10.0, active, has_audio=False) -> frames 150..450
    # Clip 3: Silent B-Roll with audio track (8.0s: 0.0..8.0, disabled=True) -> frames 450..690
    # Clip 4: A-Roll with audio (6.0s: 1.0..7.0) -> frames 690..870
    c1_aroll = tmp_path / "01_intro_aroll.mp4"
    c3_disabled = tmp_path / "03_walk_broll_disabled.mp4"
    c4_aroll = tmp_path / "04_outro_aroll.mp4"
    for f in (c1_aroll, c3_disabled, c4_aroll):
        f.write_bytes(b"media")

    entries = [
        MultiClipTimelineEntry(
            video_path=c1_aroll,
            width=1920,
            height=1080,
            fps_num=30,
            fps_den=1,
            duration_sec=15.0,
            audio_track_count=1,
            segments=[{"start_sec": 2.0, "end_sec": 7.0, "etiket": "Anlatim", "sebep": "Intro", "disabled": False}],
        ),
        MultiClipTimelineEntry(
            video_path=drone_clip,
            width=1920,
            height=1080,
            fps_num=30,
            fps_den=1,
            duration_sec=10.0,
            audio_track_count=0,
            segments=[{"start_sec": 0.0, "end_sec": 10.0, "etiket": "B-Roll", "sebep": "Silent B-Roll (video-only)", "disabled": False}],
        ),
        MultiClipTimelineEntry(
            video_path=c3_disabled,
            width=1920,
            height=1080,
            fps_num=30,
            fps_den=1,
            duration_sec=8.0,
            audio_track_count=1,
            segments=[{"start_sec": 0.0, "end_sec": 8.0, "etiket": "B-Roll", "sebep": "Silent B-Roll [Disabled]", "disabled": True}],
        ),
        MultiClipTimelineEntry(
            video_path=c4_aroll,
            width=1920,
            height=1080,
            fps_num=30,
            fps_den=1,
            duration_sec=15.0,
            audio_track_count=1,
            segments=[{"start_sec": 1.0, "end_sec": 7.0, "etiket": "Anlatim", "sebep": "Outro", "disabled": False}],
        ),
    ]

    # --- DaVinci Resolve FCPXML v1.9 ---
    dv_path, dv_meta = export_multiclip_davinci_fcpxml(
        clip_entries=entries,
        output_fcpxml_path=tmp_path / "broll_davinci.fcpxml",
        timeline_width=1920,
        timeline_height=1080,
        timeline_fps=30.0,
    )
    assert dv_meta["clip_count"] == 4
    assert dv_meta["total_frames"] == 870  # (5 + 10 + 8 + 6) * 30

    dv_root = ET.fromstring(dv_path.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
    assets_by_name = {
        el.attrib["name"]: el for el in dv_root.findall("./resources/asset")
    }
    assert assets_by_name["02_drone_no_audio.mp4"].attrib["hasAudio"] == "0"
    assert "audioSources" not in assets_by_name["02_drone_no_audio.mp4"].attrib
    assert assets_by_name["01_intro_aroll.mp4"].attrib["hasAudio"] == "1"

    spine_clips = dv_root.findall(".//spine/asset-clip")
    assert len(spine_clips) == 4
    # Exact contiguous offsets: 0s, 5s, 15s, 23s
    offsets_sec = [float(_parse_fcpxml_seconds(sc.attrib["offset"])) for sc in spine_clips]
    assert offsets_sec == [0.0, 5.0, 15.0, 23.0]
    assert "enabled" not in spine_clips[0].attrib
    assert "enabled" not in spine_clips[1].attrib
    assert spine_clips[2].attrib.get("enabled") == "0"
    assert "enabled" not in spine_clips[3].attrib

    # --- Adobe Premiere Pro XML (XMEML v5) ---
    pr_path, pr_meta = export_multiclip_premiere_xml(
        clip_entries=entries,
        output_xml_path=tmp_path / "broll_premiere.xml",
        timeline_width=1920,
        timeline_height=1080,
        timeline_fps=30.0,
    )
    assert pr_meta["clip_count"] == 4
    assert pr_meta["total_frames"] == 870

    pr_root = ET.fromstring(pr_path.read_text(encoding="utf-8").split("<!DOCTYPE xmeml>\n", 1)[1])
    v1_items = pr_root.findall("sequence/media/video/track[1]/clipitem")
    assert len(v1_items) == 4
    v1_ranges = [(int(ci.findtext("start") or "0"), int(ci.findtext("end") or "0")) for ci in v1_items]
    assert v1_ranges == [(0, 150), (150, 450), (450, 690), (690, 870)]
    assert [ci.findtext("enabled") for ci in v1_items] == ["TRUE", "TRUE", "FALSE", "TRUE"]

    # Drone clip (item 2) has no <audio> block in <file><media> and no A1 clipitem;
    # subsequent audio clips (items 3 & 4) sit at exact synced frames (450..690) and (690..870) on A1!
    drone_file_media = v1_items[1].find("file/media")
    assert drone_file_media is not None and drone_file_media.find("audio") is None

    a1_items = pr_root.findall("sequence/media/audio/track[1]/clipitem")
    assert len(a1_items) == 3  # Only clips 1, 3, and 4 have audio!
    a1_ranges = [(int(ci.findtext("start") or "0"), int(ci.findtext("end") or "0")) for ci in a1_items]
    assert a1_ranges == [(0, 150), (450, 690), (690, 870)]
    assert [ci.findtext("enabled") for ci in a1_items] == ["TRUE", "FALSE", "TRUE"]


def test_multiclip_broll_locale_keys_all_languages() -> None:
    """5. All locale files in locales/*.json contain the new Multi-Clip Silent B-Roll UI keys."""
    import json

    locales_dir = Path(__file__).resolve().parent.parent / "locales"
    locale_files = sorted(locales_dir.glob("*.json"))
    assert len(locale_files) >= 5

    required_keys = (
        "multiclip_param_broll_title",
        "multiclip_broll_keep_short",
        "multiclip_broll_disable_short",
        "multiclip_broll_skip",
        "multiclip_broll_desc_keep_short",
        "multiclip_broll_desc_disable_short",
        "multiclip_broll_desc_skip",
    )
    for lf in locale_files:
        data = json.loads(lf.read_text(encoding="utf-8"))
        for key in required_keys:
            assert key in data and isinstance(data[key], str) and data[key].strip(), (
                f"Missing or empty key '{key}' in {lf.name}"
            )
