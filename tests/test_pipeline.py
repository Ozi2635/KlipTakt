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
