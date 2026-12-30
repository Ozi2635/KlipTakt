from __future__ import annotations

from pathlib import Path
import sys
from unittest import mock

import pytest

from core.cancellation import OperationCancelled, ProcessController
from core.pipeline import (
    RoughCutConfig,
    ShortsConfig,
    run_rough_cut_pipeline,
    run_shorts_pipeline,
)
from core.shorts_ai import SelectedShortClip
from core.transcriber import TranscriptResult, TranscriptSegment


def test_pipeline_has_no_pyside6_import() -> None:
    import ast

    src = (Path(__file__).resolve().parent.parent / "core" / "pipeline.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any(m.startswith("PySide6") or m.startswith("PyQt") for m in imported)


def test_run_rough_cut_pipeline_orchestration(tmp_path: Path) -> None:
    fake_analysis = {"video_adi": "v.mp4", "video_yolu": str(tmp_path / "v.mp4")}
    fake_plan = {
        "ozet": {
            "klip_sayisi": 4,
            "ham_sure_dk": 20.0,
            "kaba_kurgu_sure_dk": 8.0,
            "kazanc_yuzde": 60.0,
        }
    }
    events: list[tuple[int, str]] = []
    cfg = RoughCutConfig(output_dir=tmp_path / "out", editor_format="both")
    with (
        mock.patch("core.pipeline.analyze_video_for_rough_cut", return_value=(tmp_path / "a.json", fake_analysis)),
        mock.patch("core.pipeline.build_rough_cut_plan", return_value=fake_plan),
        mock.patch("core.pipeline.export_davinci_fcpxml") as mock_dv,
        mock.patch("core.pipeline.export_premiere_xml") as mock_pr,
    ):
        res = run_rough_cut_pipeline(
            tmp_path / "v.mp4",
            cfg,
            progress_callback=lambda pct, key, _: events.append((pct, key)),
        )
    mock_dv.assert_called_once()
    mock_pr.assert_called_once()
    assert res["clips"] == 4 and res["saved"] == "60"
    assert events[-1][0] == 100


def test_run_shorts_pipeline_records_ai_fallback_reason(tmp_path: Path) -> None:
    fake_probe = {
        "video": {"sure_sn": 60.0, "genislik": 1920, "yukseklik": 1080},
        "ses_akislari": [{"akis_indeksi": 0, "kanal_no": 1, "ad": "T1", "channels": 2, "sample_rate": 48000, "bit_rate": 128000}],
    }
    fake_tracks = {
        "mikrofon_indeks": 0,
        "mikrofon_kanal_no": 1,
        "oyun_indeks": 0,
        "oyun_kanal_no": 1,
        "miks_indeks": None,
        "miks_kanal_no": None,
        "kanallar": fake_probe["ses_akislari"],
    }
    fake_tr = TranscriptResult("v.mp4", 60.0, "en", 0.99, "large-v3", "cpu", [TranscriptSegment(1, 0.0, 40.0, "Hi")])
    clip = SelectedShortClip("00:00:00", "00:00:40", 0.0, 40.0, "Title", "Desc", "Reason")

    def _fake_ollama(*args, on_fallback=None, **kwargs):
        if on_fallback:
            on_fallback("no_valid_clips")
        return [clip]

    cfg = ShortsConfig(
        output_dir=tmp_path / "out",
        shorts_engine="ollama",
        shorts_style="story",
        shorts_output_mode="mp4_only",
        framing_mode="center",
    )
    with (
        mock.patch("core.pipeline.probe_media", return_value=fake_probe),
        mock.patch("core.pipeline.detect_audio_tracks", return_value=fake_tracks),
        mock.patch("core.pipeline.build_transcript_cache_path", return_value=tmp_path / "missing.json"),
        mock.patch("core.pipeline.extract_16k_mono_wav"),
        mock.patch("core.pipeline.transcribe_in_subprocess", return_value=fake_tr),
        mock.patch("core.pipeline.select_clips_ollama", side_effect=_fake_ollama),
        mock.patch("core.pipeline.generate_ass_subtitles", return_value=2),
        mock.patch("core.pipeline.render_short_video"),
        mock.patch("core.pipeline.save_short_metadata_txt"),
    ):
        res = run_shorts_pipeline(tmp_path / "v.mp4", cfg)
    assert res["count"] == 1
    assert res["mp4_count"] == 1
    assert res["ai_fallback_reason"] == "no_valid_clips"


def test_pipeline_respects_cancellation(tmp_path: Path) -> None:
    ctrl = ProcessController()
    ctrl.cancel(stage="pre_start")
    with pytest.raises(OperationCancelled):
        run_rough_cut_pipeline(tmp_path / "v.mp4", RoughCutConfig(output_dir=tmp_path), controller=ctrl)
    with pytest.raises(OperationCancelled):
        run_shorts_pipeline(tmp_path / "v.mp4", ShortsConfig(output_dir=tmp_path), controller=ctrl)


def test_shorts_config_and_three_track_cache_hit_parity(tmp_path: Path) -> None:
    from core.transcriber import build_transcript_cache_path

    vid = tmp_path / "squad_3ch.mp4"
    vid.write_bytes(b"v" * 64)

    # 1) Rough Cut / AI Edit (mic_idx=0, sec_idx=2) and Shorts must share the exact same cache path
    with mock.patch("core.transcriber.CACHE_DIR", tmp_path / "cache"):
        rc_cache = build_transcript_cache_path(
            video_path=vid,
            audio_stream_index=0,
            language="tr",
            model_name="large-v3",
            initial_prompt="",
            secondary_audio_stream_index=2,
        )
        # Seed shared cache as if Rough Cut or AI Edit already ran
        shared_tr = TranscriptResult(
            video_name=vid.name,
            duration_sec=60.0,
            language="tr",
            language_probability=0.98,
            model="large-v3",
            device="cpu",
            segments=[
                TranscriptSegment(1, 0.0, 20.0, "Benim mikrofonum."),
                TranscriptSegment(2, 20.5, 42.0, "Discord arkadas sesi burada!"),
            ],
            checked_with_retry=True,
        )
        shared_tr.save_json(rc_cache)

        fake_probe = {
            "video": {"sure_sn": 60.0, "genislik": 1920, "yukseklik": 1080},
            "ses_akislari": [
                {"akis_indeksi": 0, "kanal_no": 1, "ad": "Mic", "channels": 1, "sample_rate": 48000, "bit_rate": 128000},
                {"akis_indeksi": 1, "kanal_no": 2, "ad": "Game", "channels": 2, "sample_rate": 48000, "bit_rate": 192000},
                {"akis_indeksi": 2, "kanal_no": 3, "ad": "Discord", "channels": 2, "sample_rate": 48000, "bit_rate": 128000},
            ],
        }
        fake_tracks = {
            "mikrofon_indeks": 0,
            "mikrofon_kanal_no": 1,
            "oyun_indeks": 1,
            "oyun_kanal_no": 2,
            "ikincil_konusma_indeks": 2,
            "ikincil_konusma_kanal_no": 3,
            "miks_indeks": None,
            "miks_kanal_no": None,
            "kanallar": fake_probe["ses_akislari"],
        }
        clip = SelectedShortClip("00:00:00", "00:00:42", 0.0, 42.0, "Squad", "Desc", "Reason")

        cfg = ShortsConfig(
            output_dir=tmp_path / "out",
            speech_lang="tr",
            shorts_engine="fast",
            shorts_style="story",
            shorts_output_mode="mp4_only",
            mic_track=1,
            game_track=2,
            secondary_speech_track=3,
        )
        assert cfg.secondary_speech_track == 3

        captured_sub_tr: list[TranscriptResult] = []

        def _fake_ass(transcript, *args, **kwargs):
            captured_sub_tr.append(transcript)
            return 2

        with (
            mock.patch("core.pipeline.probe_media", return_value=fake_probe),
            mock.patch("core.pipeline.detect_audio_tracks", return_value=fake_tracks) as mock_det,
            mock.patch("core.pipeline.extract_16k_mono_wav") as mock_ext_single,
            mock.patch("core.pipeline.extract_speech_16k_mono_wav") as mock_ext_dual,
            mock.patch("core.pipeline.load_wav_as_numpy", return_value=([0.0] * 16000, 16000)),
            mock.patch("core.pipeline.analyze_action_peaks", return_value={"saniye_bazli": []}),
            mock.patch("core.pipeline.transcribe_in_subprocess") as mock_whisper,
            mock.patch("core.pipeline.select_clips_fast_no_ai", return_value=[clip]),
            mock.patch("core.pipeline.generate_ass_subtitles", side_effect=_fake_ass),
            mock.patch("core.pipeline.render_short_video") as mock_render,
            mock.patch("core.pipeline.save_short_metadata_txt"),
        ):
            res = run_shorts_pipeline(vid, cfg)

        # 100% Whisper cache hit: Whisper and dual speech extraction must NOT run
        assert mock_det.call_args.kwargs["secondary_speech_override"] == 3
        assert mock_whisper.call_count == 0
        assert mock_ext_dual.call_count == 0
        # Only game audio was extracted for Fast Mode action peaks
        assert mock_ext_single.call_count == 1
        assert mock_ext_single.call_args.kwargs["audio_stream_index"] == 1
        # Combined Mic+Discord transcript reached subtitle generation
        assert len(captured_sub_tr) == 1
        assert any("Discord arkadas sesi" in s.text for s in captured_sub_tr[0].segments)
        # Render received secondary_speech_track=2 (0-based stream index)
        assert mock_render.call_args.kwargs["audio_stream_indices"] == [1, 0]
        assert mock_render.call_args.kwargs["secondary_speech_track"] == 2
        assert res["mp4_count"] == 1


def test_shorts_worker_passes_secondary_speech_track_to_shorts_config(tmp_path: Path) -> None:
    try:
        from ui import UserSettings
        from ui.app import ProcessingWorker
    except ImportError:
        return

    vid = tmp_path / "worker_3ch.mp4"
    vid.write_bytes(b"v")
    captured_cfg: list[ShortsConfig] = []

    def _fake_shorts(video_path, config, controller=None, progress_callback=None):
        captured_cfg.append(config)
        return {"count": 0, "output_dir": str(config.output_dir)}

    worker = ProcessingWorker(
        mode="shorts",
        video_path=vid,
        settings=UserSettings(output_dir=str(tmp_path / "out")),
        txt_labels={},
        mic_track=1,
        game_track=2,
        secondary_speech_track=3,
    )
    with mock.patch("ui.app.run_shorts_pipeline", side_effect=_fake_shorts):
        worker.run()

    assert len(captured_cfg) == 1
    assert captured_cfg[0].mic_track == 1
    assert captured_cfg[0].game_track == 2
    assert captured_cfg[0].secondary_speech_track == 3


def test_get_unique_path_files_and_directories(tmp_path: Path) -> None:
    from core import get_unique_path

    # File numbering: non-existent -> same, 1st collision -> _2, 2nd collision -> _3
    f1 = tmp_path / "video_davinci.fcpxml"
    assert get_unique_path(f1) == f1
    f1.write_text("first", encoding="utf-8")

    f2 = get_unique_path(f1)
    assert f2 == tmp_path / "video_davinci_2.fcpxml"
    f2.write_text("second", encoding="utf-8")

    f3 = get_unique_path(f1)
    assert f3 == tmp_path / "video_davinci_3.fcpxml"

    # Directory numbering: non-existent -> same, 1st collision -> _2, 2nd collision -> _3
    d1 = tmp_path / "export_dir"
    assert get_unique_path(d1) == d1
    d1.mkdir()

    d2 = get_unique_path(d1)
    assert d2 == tmp_path / "export_dir_2"
    d2.mkdir()

    d3 = get_unique_path(d1)
    assert d3 == tmp_path / "export_dir_3"


def test_pipeline_second_run_writes_numbered_copy_without_overwriting(tmp_path: Path) -> None:
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"video")
    out_dir = tmp_path / "out"
    fake_analysis = {"video_adi": vid.name, "video_yolu": str(vid)}
    fake_plan = {
        "ozet": {
            "klip_sayisi": 2,
            "ham_sure_dk": 10.0,
            "kaba_kurgu_sure_dk": 5.0,
            "kazanc_yuzde": 50.0,
        }
    }

    def _write_marker_file(plan, out_path, **kwargs):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(f"written:{out_path.name}", encoding="utf-8")

    cfg = RoughCutConfig(output_dir=out_dir, editor_format="both")
    with (
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.pipeline.analyze_video_for_rough_cut", return_value=(tmp_path / "a.json", fake_analysis)),
        mock.patch("core.pipeline.build_rough_cut_plan", return_value=fake_plan),
        mock.patch("core.pipeline.export_davinci_fcpxml", side_effect=_write_marker_file),
        mock.patch("core.pipeline.export_premiere_xml", side_effect=_write_marker_file),
    ):
        res1 = run_rough_cut_pipeline(vid, cfg)
        res2 = run_rough_cut_pipeline(vid, cfg)

    assert res1["files"] == ["clip_rough_cut.fcpxml", "clip_premiere.xml"]
    assert res2["files"] == ["clip_rough_cut_2.fcpxml", "clip_premiere_2.xml"]
    assert (out_dir / "clip_rough_cut.fcpxml").read_text(encoding="utf-8") == "written:clip_rough_cut.fcpxml"
    assert (out_dir / "clip_rough_cut_2.fcpxml").read_text(encoding="utf-8") == "written:clip_rough_cut_2.fcpxml"
    assert (out_dir / "clip_premiere.xml").read_text(encoding="utf-8") == "written:clip_premiere.xml"
    assert (out_dir / "clip_premiere_2.xml").read_text(encoding="utf-8") == "written:clip_premiere_2.xml"


def test_plan_cache_path_distinguishes_same_name_different_videos(tmp_path: Path) -> None:
    from core import build_plan_cache_path

    dir_a = tmp_path / "folder_a"
    dir_b = tmp_path / "folder_b"
    dir_a.mkdir()
    dir_b.mkdir()
    vid_a = dir_a / "kayit.mov"
    vid_b = dir_b / "kayit.mov"
    vid_a.write_bytes(b"short")
    vid_b.write_bytes(b"much longer video payload")

    cache_dir = tmp_path / "cache"
    p_a = build_plan_cache_path(vid_a, "rough", cache_dir=cache_dir)
    p_b = build_plan_cache_path(vid_b, "rough", cache_dir=cache_dir)
    p_a_again = build_plan_cache_path(vid_a, "rough", cache_dir=cache_dir)

    assert p_a != p_b
    assert p_a == p_a_again
    assert p_a.name.startswith("kayit_") and p_a.name.endswith("_rough_plan.json")
    assert p_b.name.startswith("kayit_") and p_b.name.endswith("_rough_plan.json")


def test_ai_edit_pipeline_cancel_before_start(tmp_path: Path) -> None:
    from core.pipeline import AIEditConfig, run_ai_edit_pipeline

    vid = tmp_path / "cancel_start.mp4"
    vid.write_bytes(b"v")
    out_dir = tmp_path / "out"
    ctrl = ProcessController()
    ctrl.cancel(stage="pre_start")

    with (
        mock.patch("core.pipeline.analyze_video_for_rough_cut") as mock_an,
        mock.patch("core.pipeline.run_ai_block_selection") as mock_sel,
        mock.patch("core.pipeline.export_davinci_fcpxml") as mock_dv,
        mock.patch("core.pipeline.export_premiere_xml") as mock_pr,
        pytest.raises(OperationCancelled),
    ):
        run_ai_edit_pipeline(
            vid,
            AIEditConfig(output_dir=out_dir, export_format="both"),
            controller=ctrl,
        )

    assert mock_an.call_count == 0
    assert mock_sel.call_count == 0
    assert mock_dv.call_count == 0
    assert mock_pr.call_count == 0
    assert not out_dir.exists() or list(out_dir.iterdir()) == []


def test_ai_edit_pipeline_cancel_between_llm_windows(tmp_path: Path) -> None:
    import json
    from core.ai_edit import AIEditBlock, select_drops_ollama
    from core.pipeline import AIEditConfig, run_ai_edit_pipeline

    vid = tmp_path / "cancel_mid.mp4"
    vid.write_bytes(b"v")
    out_dir = tmp_path / "out"
    ctrl = ProcessController()

    fake_analysis = {
        "video_adi": vid.name,
        "video_yolu": str(vid),
        "video_bilgisi": {"sure_sn": 120.0, "fps": 60.0, "genislik": 1920, "yukseklik": 1080},
        "ses_kanallari": {
            "mikrofon_kanal_no": 1,
            "oyun_kanal_no": 1,
            "ikincil_konusma_kanal_no": None,
            "miks_kanal_no": None,
            "kanallar": [{"kanal_no": 1}],
        },
        "transkript": {"dil": "tr", "kelimeler": [], "segmentler": []},
        "oyun_enerji": {"saniye_bazli": [], "yuzdelikler": {}},
    }
    # 4 blocks with window_size=2, overlap=0 -> 2 LLM windows
    blocks = [
        AIEditBlock(i, (i - 1) * 10.0, i * 10.0, f"Blok {i}.", 10)
        for i in range(1, 5)
    ]

    llm_calls = 0
    unload_calls = 0

    def _fake_urlopen(req, timeout=240):
        nonlocal llm_calls, unload_calls
        payload = json.loads(req.data.decode("utf-8"))
        if payload.get("keep_alive") == 0 and not payload.get("messages"):
            unload_calls += 1
        else:
            llm_calls += 1
            # Trigger cancel right after window 1 completes; window 2 must never be requested
            ctrl.cancel(stage="ai_edit_ollama")
        cm = mock.MagicMock()
        cm.read.return_value = json.dumps({"message": {"content": '{"drops": []}'}}).encode("utf-8")
        cm.__enter__.return_value = cm
        cm.__exit__.return_value = False
        return cm

    def _run_two_window_ollama(blocks, **kwargs):
        return select_drops_ollama(blocks=blocks, window_size=2, overlap=0)

    with (
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.pipeline.analyze_video_for_rough_cut", return_value=(tmp_path / "a.json", fake_analysis)),
        mock.patch("core.pipeline.build_ai_edit_blocks", return_value=blocks),
        mock.patch("core.pipeline.run_ai_block_selection", side_effect=_run_two_window_ollama),
        mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
        mock.patch("core.pipeline.export_davinci_fcpxml") as mock_dv,
        mock.patch("core.pipeline.export_premiere_xml") as mock_pr,
        pytest.raises(OperationCancelled),
    ):
        run_ai_edit_pipeline(
            vid,
            AIEditConfig(output_dir=out_dir, ai_engine="ollama", export_format="both"),
            controller=ctrl,
        )

    assert llm_calls == 1
    assert unload_calls == 1
    assert mock_dv.call_count == 0
    assert mock_pr.call_count == 0
    assert list(out_dir.glob("*.fcpxml")) == []
    assert list(out_dir.glob("*.xml")) == []


def test_ai_edit_pipeline_cancel_before_export(tmp_path: Path) -> None:
    from core.ai_edit import AIEditBlock, AIEditSelection
    from core.pipeline import AIEditConfig, run_ai_edit_pipeline

    vid = tmp_path / "cancel_export.mp4"
    vid.write_bytes(b"v")
    out_dir = tmp_path / "out"
    ctrl = ProcessController()

    fake_analysis = {
        "video_adi": vid.name,
        "video_yolu": str(vid),
        "video_bilgisi": {"sure_sn": 30.0, "fps": 60.0, "genislik": 1920, "yukseklik": 1080},
        "ses_kanallari": {
            "mikrofon_kanal_no": 1,
            "oyun_kanal_no": 1,
            "ikincil_konusma_kanal_no": None,
            "miks_kanal_no": None,
            "kanallar": [{"kanal_no": 1}],
        },
        "transkript": {"dil": "tr", "kelimeler": [], "segmentler": []},
        "oyun_enerji": {"saniye_bazli": [], "yuzdelikler": {}},
    }
    blocks = [AIEditBlock(1, 0.0, 10.0, "Merhaba.", 5)]
    sel = AIEditSelection(blocks=blocks, dropped_ids={}, windows_total=1, windows_processed=1)

    def _cancel_right_before_export(pct: int, status_key: str, params: dict) -> None:
        if status_key == "status_exporting_xml" and pct < 100:
            ctrl.cancel(stage="ai_edit_export")

    with (
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.pipeline.analyze_video_for_rough_cut", return_value=(tmp_path / "a.json", fake_analysis)),
        mock.patch("core.pipeline.build_ai_edit_blocks", return_value=blocks),
        mock.patch("core.pipeline.run_ai_block_selection", return_value=sel),
        mock.patch("core.pipeline.export_davinci_fcpxml") as mock_dv,
        mock.patch("core.pipeline.export_premiere_xml") as mock_pr,
        pytest.raises(OperationCancelled),
    ):
        run_ai_edit_pipeline(
            vid,
            AIEditConfig(output_dir=out_dir, ai_engine="ollama", export_format="both"),
            controller=ctrl,
            progress_callback=_cancel_right_before_export,
        )

    assert mock_dv.call_count == 0
    assert mock_pr.call_count == 0
    assert list(out_dir.glob("*.fcpxml")) == []
    assert list(out_dir.glob("*.xml")) == []


def test_ai_edit_pipeline_selection_cache_hit_cut_disable_and_force_reanalyze(tmp_path: Path) -> None:
    from core.ai_edit import AIEditBlock, AIEditSelection
    from core.pipeline import AIEditConfig, run_ai_edit_pipeline

    vid = tmp_path / "cached_ai.mp4"
    vid.write_bytes(b"video-content")
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"

    fake_analysis = {
        "video_adi": vid.name,
        "video_yolu": str(vid),
        "video_bilgisi": {"sure_sn": 60.0, "fps": 60.0, "genislik": 1920, "yukseklik": 1080},
        "ses_kanallari": {
            "mikrofon_kanal_no": 2,
            "oyun_kanal_no": 1,
            "ikincil_konusma_kanal_no": None,
            "miks_kanal_no": None,
            "kanallar": [{"kanal_no": 1}, {"kanal_no": 2}],
        },
        "transkript": {"dil": "tr", "kelimeler": [], "segmentler": []},
        "oyun_enerji": {"saniye_bazli": [], "yuzdelikler": {}},
    }
    blocks = [
        AIEditBlock(1, 0.0, 10.0, "Merhaba.", 5),
        AIEditBlock(2, 11.0, 20.0, "Eh sey.", 4),
        AIEditBlock(3, 21.0, 30.0, "Sonuc.", 5),
    ]
    sel = AIEditSelection(
        blocks=blocks,
        dropped_ids={2: "filler"},
        windows_total=1,
        windows_processed=1,
        engine="ollama",
    )

    progress_events: list[str] = []

    with (
        mock.patch("core.pipeline.CACHE_DIR", cache_dir),
        mock.patch("core.pipeline.analyze_video_for_rough_cut", return_value=(cache_dir / "a.json", fake_analysis)),
        mock.patch("core.pipeline.build_ai_edit_blocks", return_value=blocks),
        mock.patch("core.pipeline.run_ai_block_selection", return_value=sel) as mock_llm,
        mock.patch("core.pipeline.export_davinci_fcpxml") as mock_dv,
        mock.patch("core.pipeline.export_premiere_xml") as mock_pr,
    ):
        # 1) First run (Cut + DaVinci) -> cache miss, runs LLM once and writes selection cache
        res1 = run_ai_edit_pipeline(
            vid,
            AIEditConfig(output_dir=out_dir, output_mode="cut", export_format="davinci", aggressiveness="balanced"),
        )
        assert res1["selection_cache_hit"] is False
        assert mock_llm.call_count == 1
        assert mock_dv.call_count == 1

        # 2) Second run (Disable + Premiere, same LLM params) -> instant cache hit, ZERO LLM calls!
        res2 = run_ai_edit_pipeline(
            vid,
            AIEditConfig(output_dir=out_dir, output_mode="disable", export_format="premiere", aggressiveness="balanced"),
            progress_callback=lambda _pct, key, _p: progress_events.append(key),
        )
        assert res2["selection_cache_hit"] is True
        assert res2["output_mode"] == "disable"
        assert mock_llm.call_count == 1
        assert mock_pr.call_count == 1
        assert "status_cache_hit" in progress_events

        # 3) Third run with force_reanalyze=True -> bypasses cache and invokes LLM again
        res3 = run_ai_edit_pipeline(
            vid,
            AIEditConfig(
                output_dir=out_dir,
                output_mode="disable",
                export_format="davinci",
                aggressiveness="balanced",
                force_reanalyze=True,
            ),
        )
        assert res3["selection_cache_hit"] is False
        assert mock_llm.call_count == 2

    # Verify UI ProcessingWorker forwards force_reanalyze to AIEditConfig
    try:
        from ui import UserSettings
        from ui.app import ProcessingWorker
    except ImportError:
        return

    captured_ai_cfg: list[AIEditConfig] = []
    failed_msgs: list[str] = []

    def _capture_ai(video_path, config, controller=None, progress_callback=None):
        captured_ai_cfg.append(config)
        return {
            "clips": 1,
            "dropped_blocks": 0,
            "kept_blocks": 1,
            "raw_min": "1.0",
            "cut_min": "1.0",
            "saved": "0",
            "windows_total": 1,
            "windows_processed": 1,
            "windows_kept_failsafe": 0,
            "output_mode": "cut",
            "output_dir": str(config.output_dir),
        }

    worker = ProcessingWorker(
        mode="ai_edit",
        video_path=vid,
        settings=UserSettings(output_dir=str(out_dir)),
        txt_labels={},
        force_reanalyze=True,
    )
    worker.failed.connect(failed_msgs.append)
    with mock.patch("ui.app.run_ai_edit_pipeline", side_effect=_capture_ai):
        worker.run()
    assert failed_msgs == []
    assert len(captured_ai_cfg) == 1
    assert captured_ai_cfg[0].force_reanalyze is True


def test_shorts_pipeline_exports_companion_srt_and_trimmed_wav_flag_across_modes(tmp_path: Path) -> None:
    from core.transcriber import WordTimestamp

    vid = tmp_path / "story_srt.mp4"
    vid.write_bytes(b"v" * 32)
    fake_probe = {
        "video": {"sure_sn": 180.0, "genislik": 1920, "yukseklik": 1080},
        "ses_akislari": [
            {"akis_indeksi": 0, "kanal_no": 1, "ad": "Game", "channels": 2, "sample_rate": 48000, "bit_rate": 192000},
            {"akis_indeksi": 1, "kanal_no": 2, "ad": "Mic", "channels": 1, "sample_rate": 48000, "bit_rate": 128000},
        ],
    }
    fake_tracks = {
        "mikrofon_indeks": 1,
        "mikrofon_kanal_no": 2,
        "oyun_indeks": 0,
        "oyun_kanal_no": 1,
        "ikincil_konusma_indeks": None,
        "ikincil_konusma_kanal_no": None,
        "miks_indeks": None,
        "miks_kanal_no": None,
        "kanallar": fake_probe["ses_akislari"],
    }
    fake_tr = TranscriptResult(
        video_name=vid.name,
        duration_sec=180.0,
        language="tr",
        language_probability=0.99,
        model="large-v3",
        device="cpu",
        segments=[
            TranscriptSegment(
                1,
                50.0,
                55.0,
                "Harika bir vuruş oldu!",
                [
                    WordTimestamp("Harika", 50.0, 51.0),
                    WordTimestamp("bir", 51.1, 51.5),
                    WordTimestamp("vuruş", 51.6, 52.5),
                    WordTimestamp("oldu!", 52.6, 54.0),
                ],
            )
        ],
        checked_with_retry=True,
    )
    clip = SelectedShortClip("00:00:50", "00:01:30", 50.0, 90.0, "Vuruş", "Desc", "Reason")

    for mode, exp_mp4, exp_srt, exp_dv, exp_pr in (
        ("mp4_davinci", 1, 1, 1, 0),
        ("davinci_only", 0, 1, 1, 0),
        ("premiere_only", 0, 1, 0, 1),
        ("mp4_only", 1, 0, 0, 0),
    ):
        out_dir = tmp_path / f"out_{mode}"
        cfg = ShortsConfig(
            output_dir=out_dir,
            shorts_engine="fast",
            shorts_style="story",
            shorts_output_mode=mode,
            framing_mode="center",
        )
        with (
            mock.patch("core.pipeline.probe_media", return_value=fake_probe),
            mock.patch("core.pipeline.detect_audio_tracks", return_value=fake_tracks),
            mock.patch("core.pipeline.build_transcript_cache_path", return_value=tmp_path / "missing.json"),
            mock.patch("core.pipeline.extract_16k_mono_wav"),
            mock.patch("core.pipeline.load_wav_as_numpy", return_value=([0.0] * 16000, 16000)),
            mock.patch("core.pipeline.analyze_action_peaks", return_value={"saniye_bazli": []}),
            mock.patch("core.pipeline.transcribe_in_subprocess", return_value=fake_tr),
            mock.patch("core.pipeline.select_clips_fast_no_ai", return_value=[clip]),
            mock.patch("core.pipeline.render_short_video") as mock_render,
            mock.patch("core.pipeline.export_davinci_fcpxml") as mock_dv,
            mock.patch("core.pipeline.export_premiere_xml") as mock_pr,
        ):
            res = run_shorts_pipeline(vid, cfg)

        assert res["mp4_count"] == exp_mp4
        assert res["srt_count"] == exp_srt
        assert mock_render.call_count == exp_mp4
        assert mock_dv.call_count == exp_dv
        assert mock_pr.call_count == exp_pr
        if exp_dv:
            assert mock_dv.call_args.kwargs["trim_aux_wav"] is True
        if exp_pr:
            assert mock_pr.call_args.kwargs["trim_aux_wav"] is True
        srt_files = list(out_dir.glob("*.srt"))
        assert len(srt_files) == exp_srt
        if exp_srt:
            srt_txt = srt_files[0].read_text(encoding="utf-8")
            assert "00:00:00,000 -->" in srt_txt
            assert "Harika bir vuruş oldu!" in srt_txt

    # Empty transcript in clip range -> davinci_only must NOT write a 0-byte .srt file
    empty_clip = SelectedShortClip("00:02:00", "00:02:40", 120.0, 160.0, "Quiet", "D", "R")
    out_empty = tmp_path / "out_empty_srt"
    with (
        mock.patch("core.pipeline.probe_media", return_value=fake_probe),
        mock.patch("core.pipeline.detect_audio_tracks", return_value=fake_tracks),
        mock.patch("core.pipeline.build_transcript_cache_path", return_value=tmp_path / "missing.json"),
        mock.patch("core.pipeline.extract_16k_mono_wav"),
        mock.patch("core.pipeline.load_wav_as_numpy", return_value=([0.0] * 16000, 16000)),
        mock.patch("core.pipeline.analyze_action_peaks", return_value={"saniye_bazli": []}),
        mock.patch("core.pipeline.transcribe_in_subprocess", return_value=fake_tr),
        mock.patch("core.pipeline.select_clips_fast_no_ai", return_value=[empty_clip]),
        mock.patch("core.pipeline.export_davinci_fcpxml"),
    ):
        res_empty = run_shorts_pipeline(
            vid,
            ShortsConfig(output_dir=out_empty, shorts_engine="fast", shorts_output_mode="davinci_only"),
        )
    assert res_empty["srt_count"] == 0
    assert list(out_empty.glob("*.srt")) == []
