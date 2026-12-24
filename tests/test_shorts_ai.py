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


def test_select_clips_gemini_fallback_and_no_nonexistent_models(tmp_path: Path) -> None:
    src = inspect.getsource(select_clips_gemini)
    assert "gemini-3." not in src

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
    reasons = []
    with mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log):
        clips = select_clips_gemini(tr, api_key="", on_fallback=reasons.append)
    assert reasons == ["missing_api_key"]
    assert len(clips) >= 1
    assert json.dumps(clips[0].__dict__)
