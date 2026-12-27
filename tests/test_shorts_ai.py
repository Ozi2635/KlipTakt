from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
from unittest import mock

import pytest

import core.logging_utils as log_utils
from core.shorts_ai import (
    SelectedShortClip,
    _parse_raw_clip_items,
    parse_timestamp_to_seconds,
    select_clips_fast_no_ai,
    select_clips_gemini,
    select_clips_ollama,
    snap_clip_to_sentence_boundaries,
)
from core.transcriber import TranscriptResult, TranscriptSegment, WordTimestamp


def test_parse_timestamp_to_seconds() -> None:
    assert parse_timestamp_to_seconds(42.5) == 42.5
    assert parse_timestamp_to_seconds("01:02:03") == 3723.0
    assert parse_timestamp_to_seconds("02:15") == 135.0
    assert parse_timestamp_to_seconds("85.4 sn") == 85.4
    assert parse_timestamp_to_seconds("12,5s") == 12.5
    with pytest.raises(ValueError):
        parse_timestamp_to_seconds("")


def test_snap_trims_trailing_fragment_across_long_pause() -> None:
    words = [
        WordTimestamp("Bugün", 0.0, 0.5),
        WordTimestamp("bunu", 0.6, 1.0),
        WordTimestamp("detaylı", 1.1, 20.0),
        WordTimestamp("görmüştük.", 20.1, 25.0),
        WordTimestamp("Şim—", 30.2, 30.6),  # >4.5s pause, 1 hanging word
    ]
    tr = TranscriptResult("t.mp4", 45.0, "tr", 0.99, "large-v3", "cpu", [TranscriptSegment(1, 0.0, 30.6, "x", words)])
    raw = SelectedShortClip("00:00:00", "00:00:31", 0.0, 30.7, "T", "D", "R")
    snapped = snap_clip_to_sentence_boundaries(raw, tr, min_dur=25.0, max_dur=55.0)
    assert snapped.end_sec == pytest.approx(25.18, abs=0.05)


def test_snap_trims_trailing_ellipsis_fragment() -> None:
    words = [
        WordTimestamp("Bölüm", 0.0, 0.5),
        WordTimestamp("burada", 0.6, 1.0),
        WordTimestamp("tamamlandı.", 1.1, 25.0),
        WordTimestamp("Ve", 25.4, 25.6),
        WordTimestamp("şimdi...", 25.7, 26.2),
    ]
    tr = TranscriptResult("t.mp4", 45.0, "tr", 0.99, "large-v3", "cpu", [TranscriptSegment(1, 0.0, 26.2, "x", words)])
    raw = SelectedShortClip("00:00:00", "00:00:26", 0.0, 26.3, "T", "D", "R")
    snapped = snap_clip_to_sentence_boundaries(raw, tr, min_dur=25.0, max_dur=55.0)
    assert snapped.end_sec == pytest.approx(25.18, abs=0.05)


def test_snap_shifts_dependent_conjunction_start() -> None:
    words = [
        WordTimestamp("Önceki", 0.0, 0.8),
        WordTimestamp("cümle.", 0.9, 1.5),
        WordTimestamp("Çünkü", 2.0, 2.5),
        WordTimestamp("bu", 2.6, 3.0),
        WordTimestamp("önemli.", 3.1, 4.0),
        WordTimestamp("Asıl", 4.2, 4.7),
        WordTimestamp("konu", 4.8, 32.0),
        WordTimestamp("burada.", 32.1, 33.0),
    ]
    tr = TranscriptResult("t.mp4", 40.0, "tr", 0.99, "large-v3", "cpu", [TranscriptSegment(1, 0.0, 33.0, "x", words)])
    raw = SelectedShortClip("00:00:02", "00:00:33", 2.0, 33.0, "T", "D", "R")
    snapped = snap_clip_to_sentence_boundaries(raw, tr, min_dur=25.0, max_dur=55.0)
    assert snapped.start_sec <= 0.1 or snapped.start_sec >= 4.0


def test_parse_raw_clip_items_window_offset_and_stats() -> None:
    words = [
        WordTimestamp("Start", 1030.0, 1031.0),
        WordTimestamp("body", 1031.1, 1070.0),
        WordTimestamp("done.", 1070.1, 1072.0),
    ]
    tr = TranscriptResult("l.mp4", 1800.0, "en", 0.99, "large-v3", "cpu", [TranscriptSegment(1, 1030.0, 1072.0, "x", words)])
    stats = {"parse_err": 0, "dur_rejected": 0, "snap_rejected": 0, "accepted": 0}
    items = [
        {"start": "00:01:10", "end": "00:01:52", "title": "Valid", "description": "D", "reason": "R"},
        {"start": "bad", "end": "00:01:52"},
        {"start": "00:00:00", "end": "00:00:05"},
    ]
    parsed = _parse_raw_clip_items(items, tr, window_start_sec=960.0, window_end_sec=1260.0, stats=stats)
    assert len(parsed) == 1
    assert 1029.0 <= parsed[0].start_sec <= 1031.0
    assert stats == {"parse_err": 1, "dur_rejected": 1, "snap_rejected": 0, "accepted": 1}


def test_select_clips_fast_no_ai_speech_and_silent_fallback() -> None:
    segs = [
        TranscriptSegment(
            id=i + 1,
            start=i * 10.0,
            end=i * 10.0 + 9.0,
            text=f"Great moment number {i}!",
            words=[WordTimestamp("word", i * 10.0, i * 10.0 + 8.5)],
        )
        for i in range(6)
    ]
    tr = TranscriptResult("s.mp4", 60.0, "en", 0.99, "large-v3", "cpu", segs)
    energy = {"saniye_bazli": [{"saniye": s, "aksiyon_piki": s % 5 == 0, "peak_100ms_dbfs": -12.0} for s in range(60)]}
    clips = select_clips_fast_no_ai(tr, action_energy=energy)
    assert len(clips) >= 1

    silent_tr = TranscriptResult("g.mp4", 60.0, "en", 0.99, "large-v3", "cpu", [])
    silent_clips = select_clips_fast_no_ai(silent_tr, action_energy=energy)
    assert len(silent_clips) >= 1


def test_select_clips_ollama_fallback_uses_provider_and_logs_utc(tmp_path: Path) -> None:
    tr = TranscriptResult(
        "o.mp4",
        45.0,
        "en",
        0.99,
        "large-v3",
        "cpu",
        [TranscriptSegment(1, 0.0, 42.0, "Testing fallback!", [WordTimestamp("Testing", 0.0, 41.5)])],
    )
    tmp_log = tmp_path / "klipTakt.log"
    called = []
    reasons = []
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("urllib.request.urlopen", side_effect=OSError("down")),
    ):
        clips = select_clips_ollama(
            tr,
            action_energy_provider=lambda: (
                called.append(True)
                or {"saniye_bazli": [{"saniye": s, "aksiyon_piki": True, "peak_100ms_dbfs": -10.0} for s in range(45)]}
            ),
            on_fallback=reasons.append,
        )
    assert called == [True]
    assert reasons == ["ollama_connection_error"]
    assert len(clips) >= 1
    log_line = tmp_log.read_text(encoding="utf-8").strip()
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z ai_fallback engine=ollama reason=ollama_connection_error ", log_line)
    assert "parse_err=0 dur_rej=0 snap_rej=0" in log_line


def test_select_clips_gemini_rotation_auth_and_all_failed_errors(tmp_path: Path) -> None:
    import sys
    import types as pytypes
    from core.gemini_models import DEFAULT_GEMINI_MODEL, GEMINI_FALLBACK_MODELS, GeminiAPIError

    tr = TranscriptResult(
        "g.mp4",
        45.0,
        "en",
        0.99,
        "large-v3",
        "cpu",
        [TranscriptSegment(1, 0.0, 42.0, "Hello world!", [WordTimestamp("Hello", 0.0, 41.5)])],
    )
    tmp_log = tmp_path / "klipTakt.log"

    # 1) Missing key raises GeminiAPIError immediately
    with mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log):
        with pytest.raises(GeminiAPIError) as exc_missing:
            select_clips_gemini(tr, api_key="")
    assert exc_missing.value.error_kind == "missing_key"

    def _make_fake_genai(gen_fn):
        class _FakeBaseModel:
            pass

        class _FakeHttpOptions:
            def __init__(self, timeout=None):
                self.timeout = timeout

        class _FakeGenConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class _FakeModels:
            def generate_content(self, model, contents, config):
                return gen_fn(model, contents, config)

        class _FakeClient:
            def __init__(self, api_key, http_options=None):
                self.models = _FakeModels()

        fp = pytypes.ModuleType("pydantic")
        fp.BaseModel = _FakeBaseModel
        fp.Field = lambda **kwargs: None
        ft = pytypes.ModuleType("google.genai.types")
        ft.HttpOptions = _FakeHttpOptions
        ft.GenerateContentConfig = _FakeGenConfig
        fg = pytypes.ModuleType("google.genai")
        fg.Client = _FakeClient
        fg.types = ft
        froot = pytypes.ModuleType("google")
        froot.genai = fg
        return {"pydantic": fp, "google": froot, "google.genai": fg, "google.genai.types": ft}

    # 2) 404 on first model rotates to next fallback and succeeds
    calls_404: list[str] = []

    class _NotFound(Exception):
        code = 404

    def _gen_404(model, contents, config):
        calls_404.append(model)
        if model == DEFAULT_GEMINI_MODEL:
            raise _NotFound("model not found")
        resp = mock.MagicMock()
        resp.text = json.dumps(
            [{"start": "00:00:00", "end": "00:00:42", "title": "T", "description": "#shorts", "reason": "R"}]
        )
        return resp

    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch.dict(sys.modules, _make_fake_genai(_gen_404)),
    ):
        clips = select_clips_gemini(tr, api_key="key", model_name=DEFAULT_GEMINI_MODEL, retry_wait_sec=0.0)
    assert len(clips) == 1
    assert calls_404 == [DEFAULT_GEMINI_MODEL, GEMINI_FALLBACK_MODELS[1]]

    # 3) 401 fails fast without trying other models
    calls_401: list[str] = []

    class _Unauth(Exception):
        code = 401

    def _gen_401(model, contents, config):
        calls_401.append(model)
        raise _Unauth("Invalid API key")

    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch.dict(sys.modules, _make_fake_genai(_gen_401)),
        pytest.raises(GeminiAPIError) as exc_401,
    ):
        select_clips_gemini(tr, api_key="bad", model_name=DEFAULT_GEMINI_MODEL, retry_wait_sec=0.0)
    assert exc_401.value.error_kind == "auth"
    assert calls_401 == [DEFAULT_GEMINI_MODEL]

    # 4) All models 429 raises GeminiAPIError('quota')
    class _Quota(Exception):
        code = 429

    def _gen_429(model, contents, config):
        raise _Quota("429 quota exceeded")

    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch.dict(sys.modules, _make_fake_genai(_gen_429)),
        pytest.raises(GeminiAPIError) as exc_429,
    ):
        select_clips_gemini(tr, api_key="key", model_name=DEFAULT_GEMINI_MODEL, retry_wait_sec=0.0)
    assert exc_429.value.error_kind == "quota"


def test_custom_ollama_url_used_by_shorts_and_wizard(tmp_path: Path) -> None:
    import socket
    from core.pipeline import ShortsConfig, run_shorts_pipeline
    from core.shorts_ai import check_ollama_status, normalize_ollama_url

    custom_url = "http://192.168.1.50:11435/"
    assert normalize_ollama_url(custom_url) == "http://192.168.1.50:11435"
    assert normalize_ollama_url("") == "http://localhost:11434"

    # 1) select_clips_ollama sends POST to custom_url/api/chat (not localhost:11434)
    tr = TranscriptResult(
        "o.mp4",
        45.0,
        "tr",
        0.99,
        "large-v3",
        "cpu",
        [TranscriptSegment(1, 0.0, 42.0, "Merhaba dunya bu guzel bir video.", [WordTimestamp("Merhaba", 0.0, 41.5)])],
    )
    requested_urls: list[str] = []

    def _fake_urlopen(req, timeout=240):
        requested_urls.append(req.full_url)
        cm = mock.MagicMock()
        if req.full_url.endswith("/api/chat"):
            body = {
                "message": {
                    "content": json.dumps(
                        {
                            "clips": [
                                {
                                    "start": "00:00:00",
                                    "end": "00:00:42",
                                    "title": "Baslik",
                                    "description": "#shorts",
                                    "reason": "Iyi",
                                }
                            ]
                        }
                    )
                }
            }
        else:
            body = {"models": [{"name": "qwen2.5:7b"}]}
        cm.read.return_value = json.dumps(body).encode("utf-8")
        cm.__enter__.return_value = cm
        cm.__exit__.return_value = False
        return cm

    tmp_log = tmp_path / "klipTakt.log"
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
    ):
        clips = select_clips_ollama(tr, model_name="qwen2.5:7b", base_url=custom_url)
    assert len(clips) == 1
    assert requested_urls == ["http://192.168.1.50:11435/api/chat"]

    # 2) check_ollama_status (used by ShortsWizardDialog) probes (192.168.1.50, 11435) and /api/tags
    tcp_targets: list[tuple[str, int]] = []
    requested_urls.clear()

    def _fake_conn(addr, timeout=0.35):
        tcp_targets.append(addr)
        cm = mock.MagicMock()
        cm.__enter__.return_value = cm
        cm.__exit__.return_value = False
        return cm

    with (
        mock.patch.object(socket, "create_connection", side_effect=_fake_conn),
        mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
    ):
        status = check_ollama_status(base_url=custom_url)

    assert tcp_targets == [("192.168.1.50", 11435)]
    assert requested_urls == ["http://192.168.1.50:11435/api/tags"]
    assert status["server_running"] is True
    assert status["models"] == ["qwen2.5:7b"]

    # 3) run_shorts_pipeline forwards ShortsConfig.ollama_url to select_clips_ollama
    fake_probe = {
        "video": {"sure_sn": 45.0, "genislik": 1920, "yukseklik": 1080},
        "ses_akislari": [{"akis_indeksi": 0, "kanal_no": 1, "ad": "Mic", "channels": 1, "sample_rate": 48000, "bit_rate": 128000}],
    }
    fake_tracks = {
        "mikrofon_indeks": 0,
        "mikrofon_kanal_no": 1,
        "oyun_indeks": 0,
        "oyun_kanal_no": 1,
        "ikincil_konusma_indeks": None,
        "ikincil_konusma_kanal_no": None,
        "miks_indeks": None,
        "miks_kanal_no": None,
        "kanallar": fake_probe["ses_akislari"],
    }
    cfg = ShortsConfig(
        output_dir=tmp_path / "out",
        shorts_engine="ollama",
        shorts_style="story",
        shorts_output_mode="mp4_only",
        ollama_url=custom_url,
    )
    with (
        mock.patch("core.pipeline.probe_media", return_value=fake_probe),
        mock.patch("core.pipeline.detect_audio_tracks", return_value=fake_tracks),
        mock.patch("core.pipeline.build_transcript_cache_path", return_value=tmp_path / "missing.json"),
        mock.patch("core.pipeline.extract_16k_mono_wav"),
        mock.patch("core.pipeline.transcribe_in_subprocess", return_value=tr),
        mock.patch("core.pipeline.select_clips_ollama", return_value=[]) as mock_sel,
    ):
        run_shorts_pipeline(tmp_path / "v.mp4", cfg)

    assert mock_sel.call_args.kwargs["base_url"] == custom_url
