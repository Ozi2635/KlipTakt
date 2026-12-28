from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
from unittest import mock

import pytest

import core.logging_utils as log_utils
from core.shorts_ai import (
    DEFAULT_MAX_SHORTS_CLIPS,
    DEFAULT_MIN_SHORT_SCORE,
    OLLAMA_CLIP_JSON_SCHEMA,
    SYSTEM_INSTRUCTION_MULTILINGUAL,
    SelectedShortClip,
    _parse_raw_clip_items,
    normalize_candidate_score,
    parse_timestamp_to_seconds,
    select_clips_fast_no_ai,
    select_clips_gemini,
    select_clips_ollama,
    select_top_shorts,
    snap_clip_to_sentence_boundaries,
    snap_to_sentence_boundaries,
    trim_or_reject_outro_clip,
)
from core.transcriber import TranscriptResult, TranscriptSegment, WordTimestamp, format_hh_mm_ss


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
        elif req.full_url.endswith("/api/version"):
            body = {"version": "0.40.26"}
        else:
            body = {"models": [{"name": "qwen3.5:4b"}]}
        cm.read.return_value = json.dumps(body).encode("utf-8")
        cm.__enter__.return_value = cm
        cm.__exit__.return_value = False
        return cm

    tmp_log = tmp_path / "klipTakt.log"
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
    ):
        clips = select_clips_ollama(tr, model_name="qwen3.5:4b", base_url=custom_url, vram_gb=6.0)
    assert len(clips) == 1
    assert requested_urls == [
        "http://192.168.1.50:11435/api/chat",
        "http://192.168.1.50:11435/api/chat",
    ]

    # 2) check_ollama_status (used by ShortsWizardDialog) probes (192.168.1.50, 11435), /api/tags & /api/version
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
    assert requested_urls == [
        "http://192.168.1.50:11435/api/tags",
        "http://192.168.1.50:11435/api/version",
    ]
    assert status["server_running"] is True
    assert status["models"] == ["qwen3.5:4b"]
    assert status["version"] == "0.40.26"
    assert status["version_outdated"] is False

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


def test_sentence_boundary_snapping_midword_start_and_midsentence_end(tmp_path: Path) -> None:
    """1. Deterministic sentence boundary snapping + MP4/ASS/FCPXML sync + conservative outro trim."""
    from core.shorts_montage import build_short_nle_plan
    from core.shorts_render import render_short_video
    from core.subtitle_gen import generate_ass_subtitles

    # Sentence 1: 0.50..7.80 ("Önceki konuyu kapattık.")
    # Sentence 2: 8.50..14.00 ("Şimdi çok kritik bir noktaya değinelim.")
    # Sentence 3: 14.60..43.50 ("Bu motor yüksek irtifada rakiplerinden hızlı tırmanıyor.")
    # Sentence 4: 44.20..51.40 ("Böyle bir avantajı doğru kullanırsanız maçı çevirirsiniz.")
    # Sentence 5: 52.10..70.00 ("Sonraki uzun cümle burada devam ediyor.")
    words = [
        WordTimestamp("Önceki", 0.50, 2.00),
        WordTimestamp("konuyu", 2.10, 5.00),
        WordTimestamp("kapattık.", 5.10, 7.80),
        WordTimestamp("Şimdi", 8.50, 9.00),
        WordTimestamp("çok", 9.05, 9.55),
        WordTimestamp("kritik", 9.60, 11.80),
        WordTimestamp("değinelim.", 11.90, 14.00),
        WordTimestamp("Bu", 14.60, 15.10),
        WordTimestamp("motor", 15.20, 30.00),
        WordTimestamp("tırmanıyor.", 30.10, 43.50),
        WordTimestamp("Böyle", 44.20, 44.80),
        WordTimestamp("bir", 44.85, 45.20),
        WordTimestamp("avantajı", 45.30, 47.60),
        WordTimestamp("kullanırsanız", 47.70, 49.60),
        WordTimestamp("çevirirsiniz.", 49.70, 51.40),
        WordTimestamp("Sonraki", 52.10, 53.00),
        WordTimestamp("uzun", 53.10, 62.00),
        WordTimestamp("ediyor.", 62.10, 70.00),
    ]
    tr = TranscriptResult(
        "flight.mp4",
        75.0,
        "tr",
        0.99,
        "large-v3",
        "cpu",
        [TranscriptSegment(1, 0.5, 70.0, "text", words)],
    )

    # Raw AI timestamp starts mid-word ("çok" @ 9.30s) and ends mid-sentence ("avantajı" @ 46.50s)
    s_snap, e_snap = snap_to_sentence_boundaries(tr, start_sec=9.30, end_sec=46.50)
    # Pulled back to Sentence 2 start ("Şimdi" @ 8.50 - 0.13 = 8.37s, safely > 7.80s)
    assert s_snap == pytest.approx(8.37, abs=0.05)
    assert s_snap > 7.80
    # Extended forward 4.9s to Sentence 4 completion ("çevirirsiniz." @ 51.40 + 0.18 = 51.58s, < 52.10s)
    assert e_snap == pytest.approx(51.58, abs=0.05)
    assert e_snap < 52.10
    assert (e_snap - s_snap) <= 58.5

    # When extending forward would breach max_dur (58.5s), pull back to previous completed sentence end
    s_cap, e_cap = snap_to_sentence_boundaries(tr, start_sec=0.50, end_sec=56.00, max_dur=55.0)
    assert s_cap == pytest.approx(0.37, abs=0.05)
    # Extending to 70.0s exceeds max_dur=55.0 -> pulls back to "çevirirsiniz." (51.40 + 0.18 = 51.58s)
    assert e_cap == pytest.approx(51.58, abs=0.05)
    assert (e_cap - s_cap) <= 55.5

    # Verify MP4 (-ss/-t), ASS subtitles, and DaVinci FCPXML plan all share exact snapped (s_snap, e_snap)
    snapped_clip = SelectedShortClip(
        "00:00:08", "00:00:51", s_snap, e_snap, "Title", "#shorts", "Reason", score=8.8
    )
    ass_file = tmp_path / "sub.ass"
    generate_ass_subtitles(tr, snapped_clip.start_sec, snapped_clip.end_sec, ass_file)
    ass_txt = ass_file.read_text(encoding="utf-8-sig")
    assert "Şimdi" in ass_txt and "çevirirsiniz." in ass_txt
    assert "kapattık." not in ass_txt and "Sonraki" not in ass_txt

    nle_plan = build_short_nle_plan(tmp_path / "flight.mp4", snapped_clip, {"kanallar": []})
    assert nle_plan["klipler"][0]["start_sec"] == pytest.approx(s_snap)
    assert nle_plan["klipler"][0]["end_sec"] == pytest.approx(e_snap)

    captured_cmd: list[str] = []

    def _fake_ff(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        captured_cmd.extend(cmd)
        (work_dir / "out_final.mp4").write_bytes(b"mp4")

    src_mp4 = tmp_path / "flight.mp4"
    src_mp4.write_bytes(b"v")
    with (
        mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_fake_ff),
    ):
        render_short_video(
            source_video=src_mp4,
            clip=snapped_clip,
            ass_subtitle_path=ass_file,
            output_mp4_path=tmp_path / "out.mp4",
            burn_subtitles=False,
            audio_stream_indices=[0],
        )
    ss_val = float(captured_cmd[captured_cmd.index("-ss") + 1])
    t_val = float(captured_cmd[captured_cmd.index("-t") + 1])
    assert ss_val == pytest.approx(s_snap, abs=1e-3)
    assert t_val == pytest.approx(e_snap - s_snap, abs=1e-3)

    # Conservative outro trim: strips attached trailing farewell/subscribe sentence while keeping main story
    outro_words = [
        WordTimestamp("Harika", 100.0, 101.0),
        WordTimestamp("manevrayla", 101.1, 124.0),
        WordTimestamp("kazandık!", 124.1, 126.0),
        WordTimestamp("İzlediğiniz", 126.8, 127.4),
        WordTimestamp("için", 127.5, 127.8),
        WordTimestamp("teşekkürler,", 127.9, 128.8),
        WordTimestamp("abone", 128.9, 129.3),
        WordTimestamp("olun.", 129.4, 130.2),
    ]
    outro_tr = TranscriptResult(
        "end.mp4",
        131.0,
        "tr",
        0.99,
        "large-v3",
        "cpu",
        [TranscriptSegment(1, 100.0, 130.2, "x", outro_words)],
    )
    clip_with_outro = SelectedShortClip("00:01:40", "00:02:10", 99.9, 130.4, "T", "D", "R", score=8.4)
    trimmed = trim_or_reject_outro_clip(clip_with_outro, outro_tr)
    assert trimmed is not None
    assert trimmed.end_sec == pytest.approx(126.18, abs=0.05)


def test_select_top_shorts_strict_quality_bar_and_no_quota_padding() -> None:
    """2. Strict quality threshold (>= 7.0) + strict max_clips ceiling (zero quota-padding)."""
    assert DEFAULT_MAX_SHORTS_CLIPS == 5
    assert DEFAULT_MIN_SHORT_SCORE == 7.0
    assert normalize_candidate_score(85) == 8.5
    assert normalize_candidate_score(6.4) == 6.4

    # Case A: max_clips=8, 6 candidates total, ONLY 2 score >= 7.0 -> returns exactly 2 (never pads to 8!)
    sparse_pool = [
        SelectedShortClip("00:01:00", "00:01:40", 60.0, 100.0, "Filler 1", "D", "R", score=5.2),
        SelectedShortClip("00:03:00", "00:03:42", 180.0, 222.0, "Good B", "D", "R", score=7.4),
        SelectedShortClip("00:05:00", "00:05:40", 300.0, 340.0, "Filler 2", "D", "R", score=6.9),
        SelectedShortClip("00:08:00", "00:08:44", 480.0, 524.0, "Best A", "D", "R", score=9.3),
        SelectedShortClip("00:11:00", "00:11:40", 660.0, 700.0, "Outro", "D", "R", score=3.5),
        SelectedShortClip("00:14:00", "00:14:40", 840.0, 880.0, "Meh", "D", "R", score=6.8),
    ]
    top_two = select_top_shorts(sparse_pool, max_clips=8, min_score=7.0)
    assert len(top_two) == 2
    assert [c.title for c in top_two] == ["Best A", "Good B"]
    assert [c.score for c in top_two] == [9.3, 7.4]

    # Case B: 15 non-overlapping candidates all >= 7.0 with max_clips=8 -> returns top 8 sorted best-first
    dense_pool = [
        SelectedShortClip(
            format_hh_mm_ss(i * 100.0),
            format_hh_mm_ss(i * 100.0 + 40.0),
            i * 100.0,
            i * 100.0 + 40.0,
            f"Clip_{i:02d}",
            "D",
            "R",
            score=round(7.0 + (i * 0.2), 2),
        )
        for i in range(15)
    ]
    top_eight = select_top_shorts(dense_pool, max_clips=8, min_score=7.0)
    assert len(top_eight) == 8
    scores = [c.score for c in top_eight]
    assert scores == sorted(scores, reverse=True)
    assert top_eight[0].title == "Clip_14"  # _shorts_01 gets the highest-scored candidate (9.8)
    assert top_eight[-1].title == "Clip_07"  # 8th highest (8.4)


def test_select_top_shorts_overlap_dedup_and_zero_candidates_clean(tmp_path: Path) -> None:
    """3. Overlap deduplication (>40% keeps higher score) & clean 0-clip completion when all < 7.0."""
    from core.pipeline import ShortsConfig, run_shorts_pipeline

    # Overlapping candidates from 1-min sliding window overlap: [240..282] (score 7.6) vs [250..292] (score 9.1)
    # Overlap = 32s / 42s = 76% > 40% -> keeps only score 9.1
    c_low = SelectedShortClip("00:04:00", "00:04:42", 240.0, 282.0, "Win1", "D", "R", score=7.6)
    c_high = SelectedShortClip("00:04:10", "00:04:52", 250.0, 292.0, "Win2", "D", "R", score=9.1)
    c_distinct = SelectedShortClip("00:10:00", "00:10:40", 600.0, 640.0, "Win3", "D", "R", score=8.0)

    deduped = select_top_shorts([c_low, c_high, c_distinct], max_clips=5, min_score=7.0)
    assert [c.title for c in deduped] == ["Win2", "Win3"]

    # All candidates below threshold -> empty list (no crash)
    below_bar = [
        SelectedShortClip("00:01:00", "00:01:40", 60.0, 100.0, "Low1", "D", "R", score=6.5),
        SelectedShortClip("00:03:00", "00:03:40", 180.0, 220.0, "Low2", "D", "R", score=4.0),
    ]
    assert select_top_shorts(below_bar, max_clips=5, min_score=7.0) == []

    # Ollama returning only low-score (< 7.0) or empty clips must NOT pad via fast fallback!
    words = [WordTimestamp("Merhaba", 0.0, 1.0), WordTimestamp("dünya.", 1.1, 42.0)]
    tr = TranscriptResult("v.mp4", 60.0, "tr", 0.99, "large-v3", "cpu", [TranscriptSegment(1, 0.0, 42.0, "x", words)])

    def _fake_ollama_resp(req, timeout=240):
        cm = mock.MagicMock()
        body = {
            "message": {
                "content": json.dumps(
                    {
                        "clips": [
                            {
                                "start": "00:00:00",
                                "end": "00:00:40",
                                "score": 5.5,
                                "title": "Weak",
                                "description": "#shorts",
                                "reason": "Weak",
                            }
                        ]
                    }
                )
            }
        }
        cm.read.return_value = json.dumps(body).encode("utf-8")
        cm.__enter__.return_value = cm
        cm.__exit__.return_value = False
        return cm

    fallback_reasons: list[str] = []
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"),
        mock.patch("urllib.request.urlopen", side_effect=_fake_ollama_resp),
    ):
        empty_res = select_clips_ollama(
            tr,
            max_clips=5,
            min_score=7.0,
            on_fallback=fallback_reasons.append,
        )
    assert empty_res == []
    assert fallback_reasons == []  # No false fallback when Ollama responded validly!

    # Pipeline finishes cleanly with count == 0
    fake_probe = {
        "video": {"sure_sn": 60.0, "genislik": 1920, "yukseklik": 1080},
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
    with (
        mock.patch("core.pipeline.probe_media", return_value=fake_probe),
        mock.patch("core.pipeline.detect_audio_tracks", return_value=fake_tracks),
        mock.patch("core.pipeline.build_transcript_cache_path", return_value=tmp_path / "none.json"),
        mock.patch("core.pipeline.extract_16k_mono_wav"),
        mock.patch("core.pipeline.transcribe_in_subprocess", return_value=tr),
        mock.patch("core.pipeline.select_clips_ollama", return_value=[]),
    ):
        pipe_res = run_shorts_pipeline(
            tmp_path / "v.mp4",
            ShortsConfig(output_dir=tmp_path / "out", shorts_engine="ollama", max_clips=5),
        )
    assert pipe_res["count"] == 0


def test_shorts_max_clips_ui_payload_and_hardened_prompt_rules(tmp_path: Path) -> None:
    """4. Prompt negative/no-quota rules + max_clips (default 5, selectable 3/5/8) UI->backend propagation."""
    from core.pipeline import ShortsConfig, run_shorts_pipeline
    from ui import UserSettings, normalize_shorts_max_clips

    # Prompt & schema assertions
    assert "Aracımız böyleydi" in SYSTEM_INSTRUCTION_MULTILINGUAL
    assert "Ne çekelim, çok tıkandım" in SYSTEM_INSTRUCTION_MULTILINGUAL
    assert "abone olun" in SYSTEM_INSTRUCTION_MULTILINGUAL
    assert "NO QUOTA PADDING" in SYSTEM_INSTRUCTION_MULTILINGUAL
    assert '{"clips": []}' in SYSTEM_INSTRUCTION_MULTILINGUAL
    assert "score" in OLLAMA_CLIP_JSON_SCHEMA["properties"]["clips"]["items"]["properties"]
    assert "score" in OLLAMA_CLIP_JSON_SCHEMA["properties"]["clips"]["items"]["required"]

    # Default max_clips == 5 and normalization of 3 / 5 / 8
    assert UserSettings().shorts_max_clips == 5
    assert ShortsConfig(output_dir=tmp_path).max_clips == 5
    assert normalize_shorts_max_clips(3) == 3
    assert normalize_shorts_max_clips(5) == 5
    assert normalize_shorts_max_clips(8) == 8
    assert normalize_shorts_max_clips(99) == 5

    # Verify Ollama window prompt contains NO fixed clip count quota and allows empty []
    tr = TranscriptResult(
        "long.mp4",
        300.0,
        "tr",
        0.99,
        "large-v3",
        "cpu",
        [TranscriptSegment(1, 10.0, 52.0, "Harika bir anlatim kesiti burada basliyor.", [WordTimestamp("Harika", 10.0, 51.0)])],
    )
    sent_payloads: list[dict] = []

    def _capture_urlopen(req, timeout=240):
        sent_payloads.append(json.loads(req.data.decode("utf-8")))
        cm = mock.MagicMock()
        cm.read.return_value = json.dumps({"message": {"content": '{"clips": []}'}}).encode("utf-8")
        cm.__enter__.return_value = cm
        cm.__exit__.return_value = False
        return cm

    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"),
        mock.patch("urllib.request.urlopen", side_effect=_capture_urlopen),
    ):
        select_clips_ollama(tr, max_clips=8)

    assert len(sent_payloads) == 2
    assert sent_payloads[-1]["keep_alive"] == 0
    user_msg = sent_payloads[0]["messages"][1]["content"]
    assert "NO QUOTA RULE" in user_msg
    assert '{"clips": []}' in user_msg

    # Verify run_shorts_pipeline forwards max_clips=3 and max_clips=8 to the active engine
    fake_probe = {
        "video": {"sure_sn": 120.0, "genislik": 1920, "yukseklik": 1080},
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
    for chosen_max in (3, 5, 8):
        with (
            mock.patch("core.pipeline.probe_media", return_value=fake_probe),
            mock.patch("core.pipeline.detect_audio_tracks", return_value=fake_tracks),
            mock.patch("core.pipeline.build_transcript_cache_path", return_value=tmp_path / "none.json"),
            mock.patch("core.pipeline.extract_16k_mono_wav"),
            mock.patch("core.pipeline.transcribe_in_subprocess", return_value=tr),
            mock.patch("core.pipeline.select_clips_ollama", return_value=[]) as mock_ol,
        ):
            run_shorts_pipeline(
                tmp_path / "v.mp4",
                ShortsConfig(output_dir=tmp_path / "out", shorts_engine="ollama", max_clips=chosen_max),
            )
        assert mock_ol.call_args.kwargs["max_clips"] == chosen_max

    # Offscreen Qt UI verification of 3 | 5 | 8 selector and Story/Montage visibility
    try:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.app import KlipTaktWindow
    except ImportError:
        return

    app = QApplication.instance() or QApplication([])
    assert app is not None
    settings_file = tmp_path / "user_settings.json"
    with mock.patch("ui.SETTINGS_FILE", settings_file):
        UserSettings(ui_lang="tr", shorts_style="story", shorts_wizard_completed=True).save()
        win = KlipTaktWindow()
        try:
            win.show()
            win._switch_mode("shorts")
            assert win.btns_shorts_max_clips["5"].property("active") == "true"
            assert win.box_shorts_max_clips.isVisible() is True
            assert win.lbl_shorts_story_tip.isVisible() is True

            win._set_shorts_max_clips(8)
            assert win.settings.shorts_max_clips == 8
            assert UserSettings.load().shorts_max_clips == 8
            assert win.btns_shorts_max_clips["8"].property("active") == "true"

            win._set_shorts_max_clips(3)
            assert win.settings.shorts_max_clips == 3
            assert win.btns_shorts_max_clips["3"].property("active") == "true"

            # Montage mode hides Story-only Max Clips & finished-video tip cleanly
            win._set_shorts_style("montage")
            assert win.box_shorts_max_clips.isVisible() is False
            assert win.lbl_shorts_story_tip.isVisible() is False
        finally:
            win.close()


def test_shorts_max_clips_and_tip_locale_keys_all_languages() -> None:
    """5. Every locale file in locales/*.json contains the new Shorts Story UI keys."""
    locales_dir = Path(__file__).resolve().parent.parent / "locales"
    locale_files = sorted(locales_dir.glob("*.json"))
    assert len(locale_files) >= 5

    required_keys = (
        "shorts_param_max_clips_title",
        "shorts_max_clips_desc",
        "shorts_story_finished_video_tip",
        "done_shorts_empty",
    )
    for lf in locale_files:
        data = json.loads(lf.read_text(encoding="utf-8"))
        for key in required_keys:
            assert key in data and isinstance(data[key], str) and data[key].strip(), (
                f"Missing or empty key '{key}' in {lf.name}"
            )


def test_vram_tier_recommendations_single_recommended_model() -> None:
    """4 / 6 / 8 / 12 GB VRAM each produce strictly ONE ★ Recommended model (6 GB -> qwen3.5:4b)."""
    from core.shorts_ai import recommend_ollama_for_vram

    cases = [
        (4.0, "4gb", "qwen2.5:3b"),
        (6.0, "6gb", "qwen3.5:4b"),
        (8.0, "8gb", "qwen3:8b"),
        (12.0, "12gb_plus", "qwen3.5:9b"),
    ]
    for vram_gb, expected_tier, expected_model in cases:
        rec = recommend_ollama_for_vram(vram_gb=vram_gb, has_nvidia=True, gpu_name="Test GPU")
        assert rec["tier"] == expected_tier
        assert rec["primary_model"] == expected_model
        assert rec["recommended_models"] == [expected_model]
        assert len(rec["recommended_models"]) == 1


def test_ollama_version_check_outdated_vs_current() -> None:
    """/api/version < 0.31.2 sets version_outdated=True; 0.31.2 and 0.40.26 set version_outdated=False."""
    import socket
    from core.shorts_ai import check_ollama_status, is_ollama_version_outdated

    assert is_ollama_version_outdated("0.31.1") is True
    assert is_ollama_version_outdated("0.20.0") is True
    assert is_ollama_version_outdated("0.31.2") is False
    assert is_ollama_version_outdated("0.40.26") is False

    def _run_probe(version_str: str) -> dict:
        def _fake_conn(addr, timeout=0.35):
            cm = mock.MagicMock()
            cm.__enter__.return_value = cm
            cm.__exit__.return_value = False
            return cm

        def _fake_urlopen(req, timeout=1.5):
            cm = mock.MagicMock()
            if req.full_url.endswith("/api/version"):
                body = {"version": version_str}
            else:
                body = {"models": [{"name": "qwen3.5:4b"}]}
            cm.read.return_value = json.dumps(body).encode("utf-8")
            cm.__enter__.return_value = cm
            cm.__exit__.return_value = False
            return cm

        with (
            mock.patch.object(socket, "create_connection", side_effect=_fake_conn),
            mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
        ):
            return check_ollama_status(base_url="http://127.0.0.1:11434")

    old_status = _run_probe("0.31.1")
    assert old_status["version"] == "0.31.1"
    assert old_status["version_outdated"] is True

    new_status = _run_probe("0.40.26")
    assert new_status["version"] == "0.40.26"
    assert new_status["version_outdated"] is False


def test_shorts_ollama_payload_think_top_level_num_ctx_keep_alive_and_anti_moderator(tmp_path: Path) -> None:
    """Verify Shorts Ollama calls send top-level think=False, VRAM num_ctx, keep_alive=0 in finally,
    strip <think> blocks, and include the anti-moderator video-editor prompt rule.
    """
    from core.shorts_ai import SYSTEM_INSTRUCTION_MULTILINGUAL

    low_sys = SYSTEM_INSTRUCTION_MULTILINGUAL.lower()
    assert "video editor" in low_sys
    assert "not a content moderator" in low_sys

    tr = TranscriptResult(
        "s.mp4",
        45.0,
        "tr",
        0.99,
        "large-v3",
        "cpu",
        [
            TranscriptSegment(
                1,
                0.0,
                42.0,
                "Lan al sana dedim ve ucagi tek atista dusurdum harika bir macti!",
                [WordTimestamp("Lan", 0.0, 41.5)],
            )
        ],
    )
    payloads: list[dict] = []

    def _fake_urlopen(req, timeout=240):
        p = json.loads(req.data.decode("utf-8"))
        payloads.append(p)
        cm = mock.MagicMock()
        if p.get("keep_alive") == 0:
            body = {}
        else:
            clip_json = json.dumps(
                {
                    "clips": [
                        {
                            "start": "00:00:00",
                            "end": "00:00:42",
                            "score": 8.8,
                            "title": "Tek Atis!",
                            "description": "#shorts",
                            "reason": "Yuksek aksiyon",
                        }
                    ]
                }
            )
            body = {"message": {"content": f"<think>internal thoughts</think>{clip_json}"}}
        cm.read.return_value = json.dumps(body).encode("utf-8")
        cm.__enter__.return_value = cm
        cm.__exit__.return_value = False
        return cm

    tmp_log = tmp_path / "klipTakt.log"
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
    ):
        clips_4gb = select_clips_ollama(tr, model_name="qwen2.5:3b", vram_gb=4.0)

    assert len(clips_4gb) == 1
    assert len(payloads) == 2
    assert payloads[0]["think"] is False
    assert "think" not in payloads[0]["options"]
    assert payloads[0]["options"]["num_ctx"] == 4096
    assert payloads[0]["options"]["temperature"] == 0.2
    assert payloads[0]["options"]["top_p"] == 0.8
    assert payloads[0]["options"]["top_k"] == 20
    assert payloads[0]["options"]["repeat_penalty"] == 1.05
    assert payloads[0]["keep_alive"] == "5m"
    assert payloads[1]["keep_alive"] == 0

    payloads.clear()
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
    ):
        clips_6gb = select_clips_ollama(tr, model_name="qwen3.5:4b", vram_gb=6.0)

    assert len(clips_6gb) == 1
    assert payloads[0]["options"]["num_ctx"] == 8192
    assert payloads[1]["keep_alive"] == 0
