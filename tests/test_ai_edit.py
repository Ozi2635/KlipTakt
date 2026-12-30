from __future__ import annotations

import json
from pathlib import Path
import sys
import types as pytypes
from unittest import mock

import numpy as np
import pytest

from core import logging_utils as log_utils
from core.gemini_models import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_FALLBACK_MODELS,
    GeminiAPIError,
    build_gemini_candidate_models,
)
from core.ai_edit import (
    AIEditBlock,
    AIEditSelection,
    WINDOW_SOFT_CAP_RATIO,
    _SYSTEM_PROMPT,
    _apply_dialogue_island_guard,
    _build_window_prompt,
    _enforce_drop_cap,
    _parse_window_drops,
    _resolve_overlap_votes,
    build_ai_edit_blocks,
    build_ai_edit_plan,
    build_ai_selection_cache_path,
    load_ai_selection_cache,
    protect_intro_outro,
    save_ai_selection_cache,
    select_drops_gemini,
    select_drops_ollama,
)
from core.audio_analyzer import analyze_action_peaks
from core.pipeline import AIEditConfig, run_ai_edit_pipeline
from core.rough_cut import analyze_video_for_rough_cut
from core.transcriber import (
    TranscriptResult,
    TranscriptSegment,
    WordTimestamp,
    detect_language_multiwindow,
)


def _make_words(
    start_sec: float,
    count: int,
    step: float = 0.45,
    end_punct: str = ".",
) -> list[dict]:
    words: list[dict] = []
    t = start_sec
    for i in range(count):
        txt = f"kelime{i + 1}"
        if i == count - 1 and end_punct:
            txt += end_punct
        words.append(
            {
                "kelime": txt,
                "baslangic": round(t, 3),
                "bitis": round(t + step * 0.85, 3),
                "olasilik": 0.95,
            }
        )
        t += step
    return words


def _make_analysis(
    video_path: Path,
    duration_sec: float,
    words: list[dict],
    mic_track: int = 1,
    game_track: int = 2,
    peak_secs: set[int] | None = None,
) -> dict:
    peaks = peak_secs or set()
    rows = []
    for s in range(int(duration_sec) + 1):
        is_peak = s in peaks
        rows.append(
            {
                "saniye": s,
                "peak_100ms_dbfs": -8.0 if is_peak else -48.0,
                "rms_dbfs": -14.0 if is_peak else -52.0,
                "aksiyon_piki": is_peak,
            }
        )
    return {
        "video_adi": video_path.name,
        "video_yolu": str(video_path),
        "video_bilgisi": {"sure_sn": duration_sec, "fps": 60.0, "genislik": 1920, "yukseklik": 1080},
        "ses_kanallari": {
            "mikrofon_kanal_no": mic_track,
            "oyun_kanal_no": game_track,
            "ikincil_konusma_kanal_no": None,
            "miks_kanal_no": None,
            "kanallar": [{"kanal_no": 1}, {"kanal_no": 2}] if mic_track != game_track else [{"kanal_no": 1}],
        },
        "transkript": {"dil": "tr", "kelimeler": words, "segmentler": []},
        "oyun_enerji": {
            "saniye_bazli": rows,
            "yuzdelikler": {"peak_100ms_dbfs": {"p90": -25.0}, "rms_dbfs": {"p90": -30.0}},
        },
    }


def _fake_http_response(payload: dict | str) -> mock.MagicMock:
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    cm = mock.MagicMock()
    cm.read.return_value = raw.encode("utf-8")
    cm.__enter__.return_value = cm
    cm.__exit__.return_value = False
    return cm


def test_build_ai_edit_blocks_multitrack_and_singletrack(tmp_path: Path) -> None:
    vid = tmp_path / "demo.mp4"
    # 3 distinct speech passages separated by pauses, plus a silent peak at 45..47s
    words = (
        _make_words(0.0, 14, step=0.45)
        + _make_words(8.0, 42, step=0.40, end_punct="")
        + _make_words(30.0, 12, step=0.45)
    )
    analysis_multi = _make_analysis(vid, 60.0, words, mic_track=1, game_track=2, peak_secs={10, 45, 46, 47})
    blocks_multi = build_ai_edit_blocks(analysis_multi)

    assert blocks_multi
    assert [b.block_id for b in blocks_multi] == list(range(1, len(blocks_multi) + 1))
    speech_multi = [b for b in blocks_multi if b.has_speech]
    locked_multi = [b for b in blocks_multi if b.locked_action]
    assert all(b.duration_sec <= 28.6 for b in speech_multi)
    assert all(b.word_count <= 90 for b in speech_multi)
    assert any(b.action_level == "high" for b in speech_multi)
    assert len(locked_multi) == 1
    # 5.5s pre-roll before peak at 45s -> 39.5s; 2.5s post-roll after peak end 48s -> 50.5s
    assert locked_multi[0].start_sec == pytest.approx(39.5)
    assert locked_multi[0].end_sec == pytest.approx(50.5)

    # Single-track pre-cut MP4: game_track == mic_track disables both LOCKED_ACTION and action:high
    analysis_single = _make_analysis(vid, 60.0, words, mic_track=1, game_track=1, peak_secs={10, 45, 46, 47})
    blocks_single = build_ai_edit_blocks(analysis_single)
    assert not any(b.locked_action for b in blocks_single)
    assert all(b.action_level == "low" for b in blocks_single)


def test_locked_action_protected_even_when_llm_drops_it() -> None:
    blocks = [
        AIEditBlock(1, 0.0, 6.0, "Giris cumlesi.", 10, locked_action=False, action_level="low", has_speech=True),
        AIEditBlock(2, 6.5, 14.5, "[LOCKED: GAME ACTION]", 0, locked_action=True, action_level="high", has_speech=False),
        AIEditBlock(3, 15.0, 21.0, "Eh yani sey.", 8, locked_action=False, action_level="low", has_speech=True),
        AIEditBlock(4, 21.5, 29.5, "Sonuc degerlendirmesi.", 12, locked_action=False, action_level="low", has_speech=True),
    ]
    fake_body = {
        "message": {
            "content": json.dumps(
                {"drops": [{"id": 2, "reason": "dead_air"}, {"id": 3, "reason": "filler"}]}
            )
        }
    }
    captured_payloads: list[dict] = []

    def _fake_urlopen(req, timeout=240):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _fake_http_response(fake_body)

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        sel = select_drops_ollama(blocks, aggressiveness="balanced", vram_gb=8.0)

    assert 2 not in sel.dropped_ids
    assert sel.dropped_ids == {3: "filler"}
    assert captured_payloads[0]["think"] is False
    assert "think" not in captured_payloads[0]["options"]
    assert captured_payloads[0]["options"]["num_ctx"] == 8192
    assert captured_payloads[0]["keep_alive"] == "5m"
    assert captured_payloads[-1]["keep_alive"] == 0
    assert "LOCKED: GAME ACTION" in captured_payloads[0]["messages"][1]["content"]


def test_overlap_resolution_later_retake_wins_else_keep() -> None:
    votes = {
        1: ["filler", "retake"],   # later retake wins
        2: [None, "retake"],       # later retake wins
        3: ["filler", None],       # disagreement, not retake -> keep
        4: [None, "filler"],       # disagreement, not retake -> keep
        5: ["dead_air", "filler"], # unanimous drop -> keep latest reason
        6: ["off_topic"],          # single window vote -> drop
    }
    resolved = _resolve_overlap_votes(votes)
    assert resolved == {1: "retake", 2: "retake", 5: "filler", 6: "off_topic"}


def test_drop_cap_profiles_and_priority_restore() -> None:
    # 10 unlocked speech blocks x 10s = 100s total
    blocks = [
        AIEditBlock(i, (i - 1) * 10.0, i * 10.0, f"blk {i}", 15, locked_action=False, action_level="high" if i == 1 else "low")
        for i in range(1, 11)
    ]
    all_drops = {
        1: "retake",     # high action -> restored FIRST despite retake
        2: "off_topic",
        3: "dead_air",
        4: "filler",
        5: "filler",
        6: "user_note",
        7: "retake",
        8: "retake",
        9: "retake",
    }

    light_drops, light_restored = _enforce_drop_cap(blocks, all_drops, "light")
    assert len(light_drops) <= 3  # 30% of 100s
    assert 1 not in light_drops and 2 not in light_drops and 3 not in light_drops
    assert light_restored >= 6

    bal_drops, bal_restored = _enforce_drop_cap(blocks, all_drops, "balanced")
    assert len(bal_drops) <= 5  # 50% of 100s
    assert 1 not in bal_drops
    assert bal_restored >= 4

    strict_drops, strict_restored = _enforce_drop_cap(blocks, all_drops, "strict")
    assert len(strict_drops) <= 7  # 70% of 100s
    assert 1 not in strict_drops
    assert strict_restored >= 2


def test_window_soft_cap_and_failsafe_timeout_and_json_error(tmp_path: Path) -> None:
    blocks = [
        AIEditBlock(i, (i - 1) * 6.0, i * 6.0, f"text {i}", 12)
        for i in range(1, 11)
    ]
    # Window 1 tries to drop 9/10 blocks (90% > 85%) -> soft-capped instead of discarded to 0 cuts
    anomaly_resp = {
        "message": {"content": json.dumps({"drops": [{"id": i, "reason": "filler"} for i in range(1, 10)]})}
    }
    tmp_log = tmp_path / "klipTakt.log"
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("urllib.request.urlopen", return_value=_fake_http_response(anomaly_resp)),
    ):
        sel_anom = select_drops_ollama(blocks, aggressiveness="strict", window_size=35)
    assert sel_anom.anomaly_windows_rejected == 0
    assert sel_anom.window_soft_capped_count == 1
    assert sel_anom.windows_processed == 1
    assert len(sel_anom.dropped_ids) > 0
    assert len(sel_anom.dropped_ids) <= 7  # <= 70% strict global cap (and <= 78% window cap)
    assert "ollama_window_soft_cap" in tmp_log.read_text(encoding="utf-8")

    # Timeout -> fail-safe keep
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")),
    ):
        sel_to = select_drops_ollama(blocks, window_size=35)
    assert sel_to.windows_kept_failsafe == 1
    assert sel_to.dropped_ids == {}

    # Invalid JSON -> fail-safe keep
    bad_json_resp = {"message": {"content": "{not valid json"}}
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("urllib.request.urlopen", return_value=_fake_http_response(bad_json_resp)),
    ):
        sel_bad = select_drops_ollama(blocks, window_size=35)
    assert sel_bad.windows_kept_failsafe == 1
    assert sel_bad.dropped_ids == {}


def test_window_soft_cap_restores_by_priority_for_ollama_and_gemini(tmp_path: Path) -> None:
    """Direct _parse_window_drops + Gemini soft-cap verification:
    When 10/10 (100%) blocks are marked for drop, restores lowest-priority blocks first
    (action:high -> off_topic -> dead_air -> filler -> user_note -> retake) until <= 78%,
    keeping high-priority retake/user_note/filler drops intact without discarding the window.
    """
    blocks = [
        AIEditBlock(1, 0.0, 10.0, "Giris selami burasi onemli.", 6, action_level="high"),
        AIEditBlock(2, 10.0, 20.0, "Yan konu sohbeti uzun.", 6),
        AIEditBlock(3, 20.0, 30.0, "Sessiz bekleme anlari.", 6),
        AIEditBlock(4, 30.0, 40.0, "Eh yani kem kum.", 6),
        AIEditBlock(5, 40.0, 50.0, "Kullanici notu cikart.", 6),
        AIEditBlock(6, 50.0, 60.0, "Tekrar basladim cumleye.", 6),
        AIEditBlock(7, 60.0, 70.0, "Tekrar basladim ikinci.", 6),
        AIEditBlock(8, 70.0, 80.0, "Tekrar basladim ucuncu.", 6),
        AIEditBlock(9, 80.0, 90.0, "Tekrar basladim dorduncu.", 6),
        AIEditBlock(10, 90.0, 100.0, "Kapanis cumlesi son bolum.", 6),
    ]
    payload_100 = json.dumps(
        {
            "drops": [
                {"id": 1, "reason": "retake"},     # action:high -> restored 1st
                {"id": 2, "reason": "off_topic"},  # restored 2nd
                {"id": 3, "reason": "dead_air"},   # restored 3rd (now 7/10 = 70% <= 78%)
                {"id": 4, "reason": "filler"},
                {"id": 5, "reason": "user_note"},
                {"id": 6, "reason": "retake"},
                {"id": 7, "reason": "retake"},
                {"id": 8, "reason": "retake"},
                {"id": 9, "reason": "retake"},
                {"id": 10, "reason": "retake"},
            ]
        }
    )

    capped, was_soft_capped = _parse_window_drops(payload_100, blocks)
    assert was_soft_capped is True
    assert len(capped) == 7
    assert (len(capped) * 10.0) / 100.0 <= WINDOW_SOFT_CAP_RATIO
    assert 1 not in capped and 2 not in capped and 3 not in capped
    assert capped[4] == "filler" and capped[5] == "user_note" and capped[6] == "retake"

    # Verify Gemini path also soft-caps without discarding the window
    def _gen_100(_model, _contents, _config):
        resp = mock.MagicMock()
        resp.text = payload_100
        return resp

    tmp_log = tmp_path / "klipTakt.log"
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch.dict(sys.modules, _make_fake_gemini_modules(_gen_100)),
    ):
        sel_gem = select_drops_gemini(
            blocks,
            api_key="test-key",
            aggressiveness="strict",
            rate_limit_wait_sec=0.0,
        )

    assert sel_gem.windows_processed == 1
    assert sel_gem.anomaly_windows_rejected == 0
    assert sel_gem.window_soft_capped_count == 1
    assert 1 not in sel_gem.dropped_ids and 2 not in sel_gem.dropped_ids and 3 not in sel_gem.dropped_ids
    assert sel_gem.dropped_ids.get(6) == "retake"
    assert "gemini_window_soft_cap" in tmp_log.read_text(encoding="utf-8")


def test_build_ai_edit_plan_merge_cut_and_disable_modes(tmp_path: Path) -> None:
    vid = tmp_path / "rec.mp4"
    analysis = _make_analysis(vid, 40.0, [], mic_track=1, game_track=2)
    blocks = [
        AIEditBlock(1, 0.0, 5.0, "Bir.", 10),
        AIEditBlock(2, 5.5, 10.0, "Iki.", 10),     # gap 0.5 <= 1.2 -> merges with #1
        AIEditBlock(3, 10.4, 16.0, "Uff sey.", 8), # dropped
        AIEditBlock(4, 16.5, 22.0, "Dort.", 10),
    ]
    sel = AIEditSelection(blocks=blocks, dropped_ids={3: "filler"}, windows_total=1, windows_processed=1)

    cut_path = tmp_path / "rec_cut_plan.json"
    cut_plan = build_ai_edit_plan(analysis, sel, cut_path, output_mode="cut", merge_gap=1.2)
    assert cut_path.is_file()
    assert len(cut_plan["klipler"]) == 2
    assert all(not c["disabled"] for c in cut_plan["klipler"])

    dis_path = tmp_path / "rec_dis_plan.json"
    dis_plan = build_ai_edit_plan(analysis, sel, dis_path, output_mode="disable", merge_gap=1.2)
    assert dis_path.is_file()
    # Silent gaps are omitted; ONLY LLM-dropped speech blocks appear as disabled=True
    assert len(dis_plan["klipler"]) == 3
    assert [c["disabled"] for c in dis_plan["klipler"]] == [False, True, False]
    assert dis_plan["klipler"][1]["etiket"] == "AI-Eleme"
    assert "filler" in dis_plan["klipler"][1]["drop_reason"]


def test_rough_cut_isolate_whisper_subprocess_flag(tmp_path: Path) -> None:
    vid = tmp_path / "subproc.mp4"
    vid.write_bytes(b"v")
    fake_probe = {
        "video": {"sure_sn": 20.0, "fps": 60.0, "genislik": 1920, "yukseklik": 1080},
        "ses_akislari": [{"akis_indeksi": 0, "kanal_no": 1, "ad": "Mic"}],
    }
    fake_tracks = {
        "mikrofon_kanal_no": 1,
        "oyun_kanal_no": 1,
        "mikrofon_indeks": 0,
        "oyun_indeks": 0,
        "ikincil_konusma_indeks": None,
        "ikincil_konusma_kanal_no": None,
        "miks_kanal_no": None,
        "kanallar": [{"kanal_no": 1}],
    }
    fake_tr = TranscriptResult(
        video_name=vid.name,
        duration_sec=20.0,
        language="tr",
        language_probability=0.99,
        model="large-v3",
        device="cuda",
        segments=[
            TranscriptSegment(1, 0.0, 4.0, "Merhaba dunya.", [WordTimestamp("Merhaba", 0.0, 1.0, 0.99)]),
        ],
        checked_with_retry=True,
    )

    def _fake_popen(cmd, stdout=None, stderr=None, creationflags=0):
        # Create expected mic_16k.wav output path from ffmpeg args
        Path(cmd[-1]).write_bytes(b"RIFF")
        p = mock.MagicMock()
        p.poll.return_value = 0
        p.returncode = 0
        return p

    with (
        mock.patch("core.rough_cut.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.rough_cut.probe_media", return_value=fake_probe),
        mock.patch("core.rough_cut.detect_audio_tracks", return_value=fake_tracks),
        mock.patch("core.rough_cut.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.rough_cut.subprocess.Popen", side_effect=_fake_popen),
        mock.patch("core.rough_cut.wait_proc_cancellable", return_value=0),
        mock.patch("core.rough_cut.load_wav_as_numpy", return_value=(np.zeros(16000, dtype=np.float32), 16000)),
        mock.patch("core.rough_cut.analyze_mic_silences", return_value={"sessizlik_araliklari": []}),
        mock.patch("core.rough_cut.analyze_action_peaks", return_value={"saniye_bazli": [], "yuzdelikler": {}}),
        mock.patch("core.rough_cut.transcribe_in_subprocess", return_value=fake_tr) as mock_sub,
        mock.patch("core.rough_cut.WhisperTranscriber") as mock_inproc,
    ):
        cache_path, data = analyze_video_for_rough_cut(
            vid,
            use_cache=False,
            isolate_whisper_subprocess=True,
        )

    assert mock_sub.call_count == 1
    assert mock_inproc.call_count == 0
    assert cache_path.is_file()
    assert data["transkript"]["dil"] == "tr"


def test_run_ai_edit_pipeline_orchestration(tmp_path: Path) -> None:
    vid = tmp_path / "pipe.mp4"
    vid.write_bytes(b"v")
    out_dir = tmp_path / "out"
    words = _make_words(0.0, 12, step=0.45) + _make_words(8.0, 12, step=0.45)
    analysis = _make_analysis(vid, 20.0, words, mic_track=1, game_track=2)

    cfg = AIEditConfig(
        output_dir=out_dir,
        aggressiveness="balanced",
        output_mode="disable",
        ai_engine="ollama",
        export_format="both",
    )

    def _fake_select(blocks, **kwargs):
        return AIEditSelection(
            blocks=blocks,
            dropped_ids={blocks[-1].block_id: "filler"} if len(blocks) > 1 else {},
            windows_total=1,
            windows_processed=1,
            engine="ollama",
        )

    with (
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch("core.pipeline.analyze_video_for_rough_cut", return_value=(tmp_path / "a.json", analysis)) as mock_an,
        mock.patch("core.pipeline.run_ai_block_selection", side_effect=_fake_select),
        mock.patch("core.pipeline.export_davinci_fcpxml") as mock_dv,
        mock.patch("core.pipeline.export_premiere_xml") as mock_pr,
    ):
        summary = run_ai_edit_pipeline(vid, cfg)

    assert mock_an.call_args.kwargs["isolate_whisper_subprocess"] is True
    assert len(list((tmp_path / "cache").glob("pipe_*_ai_edit_plan.json"))) == 1
    assert mock_dv.call_count == 1
    assert mock_pr.call_count == 1
    assert summary["output_mode"] == "disable"
    assert summary["windows_processed"] == 1


def _make_fake_gemini_modules(generate_fn):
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
            return generate_fn(model, contents, config)

    class _FakeClient:
        def __init__(self, api_key, http_options=None):
            self.api_key = api_key
            self.http_options = http_options
            self.models = _FakeModels()

    fake_pydantic = pytypes.ModuleType("pydantic")
    fake_pydantic.BaseModel = _FakeBaseModel
    fake_pydantic.Field = lambda **kwargs: None

    fake_types = pytypes.ModuleType("google.genai.types")
    fake_types.HttpOptions = _FakeHttpOptions
    fake_types.GenerateContentConfig = _FakeGenConfig

    fake_genai = pytypes.ModuleType("google.genai")
    fake_genai.Client = _FakeClient
    fake_genai.types = fake_types

    fake_google = pytypes.ModuleType("google")
    fake_google.genai = fake_genai

    return {
        "pydantic": fake_pydantic,
        "google": fake_google,
        "google.genai": fake_genai,
        "google.genai.types": fake_types,
    }


def test_select_drops_gemini_large_window_and_404_model_rotation(tmp_path: Path) -> None:
    blocks = [
        AIEditBlock(i, (i - 1) * 6.0, i * 6.0, f"text {i}", 12)
        for i in range(1, 441)
    ]
    calls: list[str] = []

    class _NotFoundErr(Exception):
        code = 404

    def _gen(model, contents, config):
        calls.append(model)
        if model == "gemini-custom-404":
            raise _NotFoundErr("models/gemini-custom-404 is no longer available")
        resp = mock.MagicMock()
        resp.text = json.dumps({"drops": [{"id": 1, "reason": "filler"}]})
        return resp

    tmp_log = tmp_path / "klipTakt.log"
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch.dict(sys.modules, _make_fake_gemini_modules(_gen)),
    ):
        sel = select_drops_gemini(
            blocks,
            api_key="test-key",
            model_name="gemini-custom-404",
            rate_limit_wait_sec=0.0,
        )

    assert sel.engine == "gemini"
    assert sel.windows_total == 2
    assert sel.windows_processed == 2
    assert sel.windows_kept_failsafe == 0
    assert "gemini-custom-404" in calls and DEFAULT_GEMINI_MODEL in calls
    log_txt = tmp_log.read_text(encoding="utf-8")
    assert "gemini_model_unavailable model=gemini-custom-404" in log_txt
    assert f"gemini_ok model={DEFAULT_GEMINI_MODEL}" in log_txt


def test_select_drops_gemini_429_rotates_and_all_failed_raises(tmp_path: Path) -> None:
    blocks = [
        AIEditBlock(i, (i - 1) * 6.0, i * 6.0, f"text {i}", 12)
        for i in range(1, 11)
    ]

    class _RateLimitErr(Exception):
        code = 429

    # 1) First model hits 429 -> rotates to next fallback model and succeeds
    rot_calls: list[str] = []

    def _gen_rotate(model, contents, config):
        rot_calls.append(model)
        if model == DEFAULT_GEMINI_MODEL:
            raise _RateLimitErr("429 RESOURCE_EXHAUSTED quota exceeded")
        resp = mock.MagicMock()
        resp.text = json.dumps({"drops": [{"id": 2, "reason": "filler"}]})
        return resp

    tmp_log = tmp_path / "klipTakt.log"
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch.dict(sys.modules, _make_fake_gemini_modules(_gen_rotate)),
    ):
        sel_ok = select_drops_gemini(
            blocks,
            api_key="test-key",
            model_name=DEFAULT_GEMINI_MODEL,
            rate_limit_wait_sec=0.0,
        )
    assert sel_ok.windows_processed == 1
    assert sel_ok.dropped_ids == {2: "filler"}
    assert rot_calls.count(DEFAULT_GEMINI_MODEL) == 2
    assert GEMINI_FALLBACK_MODELS[1] in rot_calls

    # 2) All fallback models hit 429 (0 windows solved) -> raises GeminiAPIError (no silent 0-cut)
    all_calls: list[str] = []

    def _gen_all_429(model, contents, config):
        all_calls.append(model)
        raise _RateLimitErr("429 RESOURCE_EXHAUSTED quota exceeded")

    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch.dict(sys.modules, _make_fake_gemini_modules(_gen_all_429)),
        mock.patch("core.ai_edit.select_drops_ollama") as mock_ollama,
        pytest.raises(GeminiAPIError) as exc_info,
    ):
        select_drops_gemini(
            blocks,
            api_key="test-key",
            model_name=DEFAULT_GEMINI_MODEL,
            rate_limit_wait_sec=0.0,
        )

    assert mock_ollama.call_count == 0
    assert exc_info.value.error_kind == "quota"
    assert exc_info.value.locale_key == "error_gemini_quota"
    assert all_calls.count(DEFAULT_GEMINI_MODEL) == 2
    log_txt = tmp_log.read_text(encoding="utf-8")
    assert f"gemini_429 model={DEFAULT_GEMINI_MODEL}" in log_txt


def test_select_drops_gemini_auth_401_403_fails_fast_without_rotation(tmp_path: Path) -> None:
    blocks = [AIEditBlock(1, 0.0, 6.0, "Merhaba.", 5)]
    calls: list[str] = []

    class _AuthErr(Exception):
        code = 403

    def _gen_auth(model, contents, config):
        calls.append(model)
        raise _AuthErr("API key not valid. Please pass a valid API key.")

    tmp_log = tmp_path / "klipTakt.log"
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch.dict(sys.modules, _make_fake_gemini_modules(_gen_auth)),
        pytest.raises(GeminiAPIError) as exc_info,
    ):
        select_drops_gemini(
            blocks,
            api_key="bad-key",
            model_name=DEFAULT_GEMINI_MODEL,
            rate_limit_wait_sec=0.0,
        )

    assert exc_info.value.error_kind == "auth"
    assert exc_info.value.locale_key == "error_gemini_auth"
    # Must stop immediately on the very first call without rotating models
    assert calls == [DEFAULT_GEMINI_MODEL]


def test_shared_gemini_model_source_of_truth() -> None:
    import inspect
    from core import ai_edit as ai_mod
    from core import shorts_ai as sh_mod

    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert "gemini-3.5-flash-lite" in GEMINI_FALLBACK_MODELS
    assert "gemini-2.5-flash" in GEMINI_FALLBACK_MODELS
    assert ai_mod.DEFAULT_GEMINI_MODEL == DEFAULT_GEMINI_MODEL
    assert inspect.signature(sh_mod.select_clips_gemini).parameters["model_name"].default == DEFAULT_GEMINI_MODEL
    assert build_gemini_candidate_models("gemini-custom")[0] == "gemini-custom"
    assert build_gemini_candidate_models("gemini-2.5-flash").count("gemini-2.5-flash") == 1


def test_macro_blocking_keeps_short_breaths_and_splits_long_pause(tmp_path: Path) -> None:
    vid = tmp_path / "macro.mp4"
    # Breath gap of 1.8s (< 2.5s) MUST stay in the same block; 3.2s gap MUST split
    words = (
        _make_words(0.0, 6, step=0.45, end_punct=".")
        + _make_words(4.5, 6, step=0.45, end_punct=".")  # gap ~1.8s < 2.5s
        + _make_words(10.5, 6, step=0.45, end_punct=".") # gap ~3.3s >= 2.5s
    )
    analysis = _make_analysis(vid, 20.0, words, mic_track=1, game_track=2)
    blocks = build_ai_edit_blocks(analysis)
    assert len(blocks) == 2
    assert blocks[0].word_count == 12
    assert blocks[1].word_count == 6


def test_disable_omits_silent_gaps_and_bridges_by_profile(tmp_path: Path) -> None:
    vid = tmp_path / "bridge.mp4"
    # Two kept blocks separated by a 3.0s silent gap + dropped speech block + trailing silence
    analysis = _make_analysis(vid, 40.0, [], mic_track=1, game_track=2)
    blocks = [
        AIEditBlock(1, 0.0, 5.0, "Birinci.", 4),
        AIEditBlock(2, 8.0, 12.0, "Ikinci.", 4),  # gap = 3.0s
        AIEditBlock(3, 18.0, 22.0, "Eh sey.", 2), # dropped speech
    ]
    sel = AIEditSelection(blocks=blocks, dropped_ids={3: "filler"}, windows_total=1, windows_processed=1)

    # light (4.5s) and balanced (3.5s) bridge the 3.0s gap into 1 active clip; no silent gap clips
    for agg in ("light", "balanced"):
        plan = build_ai_edit_plan(analysis, sel, tmp_path / f"{agg}.json", output_mode="disable", aggressiveness=agg)
        assert not any(c["drop_reason"] == "Kontrol: Sessiz Oyun" for c in plan["klipler"])
        assert [c["disabled"] for c in plan["klipler"]] == [False, True]
        assert plan["klipler"][0]["block_ids"] == [1, 2]

    # strict (2.0s) keeps the 3.0s gap split (2 separate active clips + 1 disabled dropped block)
    strict_plan = build_ai_edit_plan(analysis, sel, tmp_path / "strict.json", output_mode="disable", aggressiveness="strict")
    assert not any(c["drop_reason"] == "Kontrol: Sessiz Oyun" for c in strict_plan["klipler"])
    assert [c["disabled"] for c in strict_plan["klipler"]] == [False, False, True]


def test_locked_action_preroll_clamped_to_speech(tmp_path: Path) -> None:
    vid = tmp_path / "preroll.mp4"
    words = _make_words(0.0, 10, step=0.5)  # speech ends ~4.925s
    # Peak at 7s: raw pre-roll 7 - 5.5 = 1.5s must clamp to speech end (~4.925s)
    analysis = _make_analysis(vid, 20.0, words, mic_track=1, game_track=2, peak_secs={7})
    blocks = build_ai_edit_blocks(analysis)
    locked = [b for b in blocks if b.locked_action]
    assert len(locked) == 1
    assert locked[0].start_sec >= blocks[0].end_sec
    assert locked[0].end_sec == pytest.approx(10.5)


def test_speech_padding_and_humming_filler_prompt(tmp_path: Path) -> None:
    assert "ta ra ra" in _SYSTEM_PROMPT and "dı rı rı" in _SYSTEM_PROMPT and "filler" in _SYSTEM_PROMPT
    vid = tmp_path / "pad.mp4"
    analysis = _make_analysis(vid, 40.0, [], mic_track=1, game_track=2)
    blocks = [AIEditBlock(1, 10.0, 15.0, "Merhaba arkadaslar.", 2)]
    sel = AIEditSelection(blocks=blocks, dropped_ids={}, windows_total=1, windows_processed=1)

    cut_plan = build_ai_edit_plan(analysis, sel, tmp_path / "p_cut.json", output_mode="cut")
    assert cut_plan["klipler"][0]["start_sec"] == pytest.approx(9.55)
    assert cut_plan["klipler"][0]["end_sec"] == pytest.approx(15.55)

    dis_plan = build_ai_edit_plan(analysis, sel, tmp_path / "p_dis.json", output_mode="disable")
    assert dis_plan["klipler"][0]["start_sec"] == pytest.approx(9.55)
    assert dis_plan["klipler"][0]["end_sec"] == pytest.approx(15.55)


def test_dialogue_island_guard_and_prompt_clarifications() -> None:
    blocks = [
        AIEditBlock(1, 0.0, 10.0, "Giris.", 15, has_speech=True),
        AIEditBlock(2, 10.5, 18.5, "Tekil off topic.", 12, has_speech=True),  # 8s < 15s -> restored
        AIEditBlock(3, 19.0, 29.0, "Devam.", 15, has_speech=True),
        AIEditBlock(4, 29.5, 35.5, "Tekil retake.", 8, has_speech=True),     # exempt -> stays dropped
        AIEditBlock(5, 36.0, 46.0, "Devam 2.", 15, has_speech=True),
        AIEditBlock(6, 46.5, 55.5, "Ardisik 1.", 14, has_speech=True),       # 2-block run -> stays dropped
        AIEditBlock(7, 56.0, 65.0, "Ardisik 2.", 14, has_speech=True),
        AIEditBlock(8, 65.5, 75.5, "Son.", 15, has_speech=True),
    ]
    drops = {2: "off_topic", 4: "retake", 6: "off_topic", 7: "dead_air"}
    guarded = _apply_dialogue_island_guard(blocks, drops)
    assert 2 not in guarded
    assert guarded[4] == "retake"
    assert guarded[6] == "off_topic" and guarded[7] == "dead_air"

    prompt = _build_window_prompt(blocks[:2], aggressiveness="balanced", edit_note="Aracı anlattığım yerleri atma")
    assert "Max ~50%" in prompt
    assert "MUST BE KEPT" in prompt


def test_rolling_transient_delta_and_speaker_source_tags(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 30, 30 * sr, endpoint=False, dtype=np.float32)
    # Constant loud aircraft engine hum (~ -18 dBFS) + sharp 150ms cannon/explosion burst at 15s
    engine = 0.14 * np.sin(2 * np.pi * 120.0 * t)
    burst_start = 15 * sr
    engine[burst_start : burst_start + int(0.15 * sr)] += 0.70 * np.sin(
        2 * np.pi * 600.0 * t[: int(0.15 * sr)]
    )
    energy = analyze_action_peaks(engine, sample_rate=sr)
    sec15 = energy["saniye_bazli"][15]
    assert "local_baseline_db" in sec15 and "transient_delta_db" in sec15
    assert sec15["transient_delta_db"] >= 9.0
    assert sec15["aksiyon_piki"] is True

    # Speaker source tags appear when mic_sessizlikler + ikincil_sessizlikler exist
    vid = tmp_path / "spk.mp4"
    words = _make_words(0.0, 4, step=0.45) + _make_words(10.0, 4, step=0.45) + _make_words(20.0, 4, step=0.45)
    an = _make_analysis(vid, 30.0, words, mic_track=1, game_track=2)
    an["mic_sessizlikler"] = {"araliklar": [{"baslangic": 8.0, "bitis": 18.0}]}
    an["ikincil_sessizlikler"] = {"araliklar": [{"baslangic": 0.0, "bitis": 8.0}]}
    blocks_tagged = build_ai_edit_blocks(an)
    assert [b.speaker_source for b in blocks_tagged] == ["mic", "discord", "both"]

    # Legacy cache without those fields omits tags silently
    an_legacy = _make_analysis(vid, 30.0, words, mic_track=1, game_track=2)
    blocks_legacy = build_ai_edit_blocks(an_legacy)
    assert all(b.speaker_source == "" for b in blocks_legacy)


def test_multiwindow_language_vote_and_cache_language_guard(tmp_path: Path) -> None:
    sr = 16000
    audio = np.zeros(120 * sr, dtype=np.float32)
    # Quiet/humming intro (first 30s), strong active speech in mid and late thirds
    audio[45 * sr : 75 * sr] = 0.25
    audio[90 * sr : 115 * sr] = 0.25

    class _FakeModel:
        def __init__(self):
            self.calls = 0

        def detect_language(self, chunk):
            self.calls += 1
            return ("tr", 0.96, [])

    mdl = _FakeModel()
    voted = detect_language_multiwindow(mdl, audio, sample_rate=sr)
    assert voted == "tr"
    assert mdl.calls == 2  # silent first third skipped, mid + late thirds voted

    # analyze_video_for_rough_cut must ignore cached 'en' analysis when language='tr' is requested
    vid = tmp_path / "lang_guard.mp4"
    vid.write_bytes(b"v")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    fake_probe = {
        "video": {"sure_sn": 20.0, "fps": 60.0, "genislik": 1920, "yukseklik": 1080},
        "ses_akislari": [{"akis_indeksi": 0, "kanal_no": 1, "ad": "Mic"}],
    }
    fake_tracks = {
        "mikrofon_kanal_no": 1,
        "oyun_kanal_no": 1,
        "mikrofon_indeks": 0,
        "oyun_indeks": 0,
        "ikincil_konusma_indeks": None,
        "ikincil_konusma_kanal_no": None,
        "miks_kanal_no": None,
        "kanallar": [{"kanal_no": 1}],
    }
    fake_tr = TranscriptResult(
        video_name=vid.name,
        duration_sec=20.0,
        language="tr",
        language_probability=0.99,
        model="large-v3",
        device="cpu",
        segments=[TranscriptSegment(1, 0.0, 3.0, "Merhaba", [WordTimestamp("Merhaba", 0.0, 1.0, 0.99)])],
        checked_with_retry=True,
    )

    def _fake_popen(cmd, stdout=None, stderr=None, creationflags=0):
        Path(cmd[-1]).write_bytes(b"RIFF")
        p = mock.MagicMock()
        p.poll.return_value = 0
        p.returncode = 0
        return p

    with mock.patch("core.rough_cut.CACHE_DIR", cache_dir):
        from core.rough_cut import build_analysis_cache_path

        stale_path = build_analysis_cache_path(vid, mic_track=1, game_track=1, language="tr", model_name="large-v3")
        stale_path.write_text(
            json.dumps({"video_adi": vid.name, "transkript": {"dil": "en", "kelimeler": [], "segmentler": []}}),
            encoding="utf-8",
        )
        with (
            mock.patch("core.rough_cut.probe_media", return_value=fake_probe),
            mock.patch("core.rough_cut.detect_audio_tracks", return_value=fake_tracks),
            mock.patch("core.rough_cut.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
            mock.patch("core.rough_cut.subprocess.Popen", side_effect=_fake_popen),
            mock.patch("core.rough_cut.wait_proc_cancellable", return_value=0),
            mock.patch("core.rough_cut.load_wav_as_numpy", return_value=(np.zeros(16000, dtype=np.float32), 16000)),
            mock.patch("core.rough_cut.analyze_mic_silences", return_value={"araliklar": []}),
            mock.patch("core.rough_cut.analyze_action_peaks", return_value={"saniye_bazli": [], "yuzdelikler": {}}),
            mock.patch("core.rough_cut.transcribe_in_subprocess", return_value=fake_tr) as mock_sub,
        ):
            _, data = analyze_video_for_rough_cut(
                vid,
                language="tr",
                use_cache=True,
                isolate_whisper_subprocess=True,
            )
            assert mock_sub.call_count == 1
            assert data["transkript"]["dil"] == "tr"
            assert "mic_sessizlikler" in data and "ikincil_sessizlikler" in data

            # Second call with matching 'tr' cache reuses it directly (no re-transcribe)
            _, data2 = analyze_video_for_rough_cut(
                vid,
                language="tr",
                use_cache=True,
                isolate_whisper_subprocess=True,
            )
            assert mock_sub.call_count == 1
            assert data2["transkript"]["dil"] == "tr"


def test_ai_edit_reaction_preroll_bridge_and_record_start_guard(tmp_path: Path) -> None:
    vid = tmp_path / "reaction_bridge.mp4"
    # Block 1 starts late at t=14.0s (record-start guard: must NOT pull 4s of startup dead air)
    # Block 2 starts at t=21.0s after ~4.6s gap (< 8.0s: must NOT trigger reaction pre-roll)
    # Block 3 starts at t=34.0s after ~10.6s gap (>= 8.0s: MUST trigger profile reaction pre-roll)
    words = (
        _make_words(14.0, 6, step=0.40)
        + _make_words(21.0, 6, step=0.40)
        + _make_words(34.0, 5, step=0.40)
    )
    analysis = _make_analysis(vid, 45.0, words, mic_track=1, game_track=2)

    expected_prerolls = {
        "strict": 3.0,
        "balanced": 4.0,
        "light": 4.5,
    }
    for agg, preroll_sec in expected_prerolls.items():
        blocks = build_ai_edit_blocks(analysis, aggressiveness=agg)
        assert len(blocks) == 3

        # 1) Record-start first block never bloats backward
        assert blocks[0].start_sec == pytest.approx(14.0)
        assert blocks[0].preroll_sec == pytest.approx(0.0)

        # 2) Short (< 8s) conversational gap never triggers pre-roll
        assert blocks[1].start_sec == pytest.approx(21.0)
        assert blocks[1].preroll_sec == pytest.approx(0.0)

        # 3) >= 8s silence rescues silent focus/aiming before reaction
        assert blocks[2].speech_start_sec == pytest.approx(34.0)
        assert blocks[2].start_sec == pytest.approx(34.0 - preroll_sec)
        assert blocks[2].preroll_sec == pytest.approx(preroll_sec)

        prompt = _build_window_prompt(blocks, aggressiveness=agg)
        assert f"reaction_preroll:{preroll_sec:.1f}s" in prompt

        # Verify downstream plan builder (both 'cut' and 'disable') never trims pre-roll back
        sel = AIEditSelection(blocks=blocks, dropped_ids={}, windows_total=1, windows_processed=1)
        for mode in ("cut", "disable"):
            plan = build_ai_edit_plan(
                analysis,
                sel,
                tmp_path / f"plan_{agg}_{mode}.json",
                output_mode=mode,
                aggressiveness=agg,
            )
            assert plan["klipler"][0]["start_sec"] == pytest.approx(14.0 - 0.45)
            assert plan["klipler"][-1]["start_sec"] == pytest.approx(34.0 - preroll_sec)


def test_protect_intro_outro_strict_mode_cut_and_disable(tmp_path: Path) -> None:
    vid = tmp_path / "bookend.mp4"
    analysis = _make_analysis(vid, 75.0, [], mic_track=1, game_track=2)
    blocks = [
        AIEditBlock(1, 0.3, 1.1, "Ee alo", 2),  # tiny mic-check noise -> stays droppable
        AIEditBlock(2, 2.5, 9.0, "Hepinize merhaba arkadaşlar, bugün yeni haritayı deniyoruz.", 9),
        AIEditBlock(3, 12.0, 21.0, "Bir maç daha atayım bakalım ne çıkacak.", 8),
        AIEditBlock(4, 22.0, 31.0, "Yoruldum ya menüde beklemekten sıkıldım.", 7),
        AIEditBlock(5, 34.0, 46.0, "Şuradan sağ kanattan tam kafasına vurdum harika oldu!", 9, action_level="high"),
        AIEditBlock(6, 55.0, 62.0, "İzlediğiniz için teşekkürler arkadaşlar, bir sonraki videoda görüşürüz!", 9),
    ]

    # LLM in strict mode tries to drop noise #1, valid intro #2, middle meta #3-#4, and valid outro #6
    llm_resp = {
        "message": {
            "content": json.dumps(
                {
                    "drops": [
                        {"id": 1, "reason": "filler"},
                        {"id": 2, "reason": "off_topic"},
                        {"id": 3, "reason": "off_topic"},
                        {"id": 4, "reason": "off_topic"},
                        {"id": 6, "reason": "off_topic"},
                    ]
                }
            )
        }
    }
    with mock.patch("urllib.request.urlopen", return_value=_fake_http_response(llm_resp)):
        sel = select_drops_ollama(blocks, aggressiveness="strict")

    assert 1 in sel.dropped_ids       # brief 'ee/alo' noise stays dropped
    assert 2 not in sel.dropped_ids   # valid opening greeting/hook is protected!
    assert 3 in sel.dropped_ids and 4 in sel.dropped_ids
    assert 5 not in sel.dropped_ids
    assert 6 not in sel.dropped_ids   # valid closing sign-off is protected!

    # Compatible with both 'cut' and 'disable' timeline modes
    cut_plan = build_ai_edit_plan(analysis, sel, tmp_path / "strict_cut.json", output_mode="cut", aggressiveness="strict")
    kept_cut_ids = [bid for clip in cut_plan["klipler"] for bid in clip["block_ids"]]
    assert 2 in kept_cut_ids and 6 in kept_cut_ids and 1 not in kept_cut_ids

    dis_plan = build_ai_edit_plan(analysis, sel, tmp_path / "strict_dis.json", output_mode="disable", aggressiveness="strict")
    active_dis_ids = [bid for clip in dis_plan["klipler"] if not clip["disabled"] for bid in clip["block_ids"]]
    disabled_dis_ids = [bid for clip in dis_plan["klipler"] if clip["disabled"] for bid in clip["block_ids"]]
    assert 2 in active_dis_ids and 6 in active_dis_ids
    assert 1 in disabled_dis_ids and 3 in disabled_dis_ids and 4 in disabled_dis_ids

    # Protective user note keeps intro locked, whereas explicit intro-drop note relaxes intro lock
    raw_drops = {1: "filler", 2: "user_note", 3: "off_topic", 4: "off_topic", 6: "off_topic"}
    kept_with_protect_note = protect_intro_outro(blocks, raw_drops, edit_note="Girişi atma, koru")
    assert 2 not in kept_with_protect_note

    dropped_with_skip_note = protect_intro_outro(blocks, raw_drops, edit_note="Girişi at, direkt aksiyona gir")
    assert 2 in dropped_with_skip_note
    assert 6 not in dropped_with_skip_note

    # Trailing matchmaking queue/menu wait must NOT be locked as a valid closing block
    queue_tail_blocks = blocks[:-1] + [
        AIEditBlock(6, 54.0, 72.0, "Eşleştirme kuyruğunda hala maç arıyor bekliyoruz lobide.", 8),
    ]
    queue_guarded = protect_intro_outro(queue_tail_blocks, {6: "dead_air"})
    assert 6 in queue_guarded


def test_universal_prompt_calibration_rules() -> None:
    blocks = [
        AIEditBlock(1, 0.0, 6.0, "Merhaba arkadaşlar bugün başlıyoruz.", 5),
        AIEditBlock(2, 16.0, 20.0, "Tam isabet!", 2, raw_start_sec=20.0),
    ]
    strict_prompt = _build_window_prompt(
        blocks,
        aggressiveness="strict",
        edit_note="Kuyruk beklemelerini kesinlikle çıkar",
        spoken_lang="tr",
    )

    # 1. Setup -> Payoff context continuity
    assert "Setup->Payoff" in strict_prompt and "Setup->Payoff" in _SYSTEM_PROMPT
    assert "1-sentence leading setup context" in strict_prompt

    # 2. Short high-energy reaction > long tangential side monologue
    assert "Short Reaction > Long Side Monologue" in strict_prompt
    assert "reaction_preroll" in strict_prompt

    # 3. In-recording meta-chatter & repetition filtering (without 'slow intros' auto-drop bug)
    assert "bir maç/posta daha atayım" in strict_prompt
    assert "bir şeyler çıkarsa kapanışa geçeriz" in strict_prompt
    assert "yoruldum" in strict_prompt
    assert "matchmaking queue or menu waiting" in strict_prompt
    assert "slow intros" not in strict_prompt

    # 4. Custom user edit note absolute priority
    assert "ABSOLUTE OVERRIDE PRIORITY" in strict_prompt
    assert "User Edit Note Absolute Priority" in strict_prompt


def test_ai_edit_system_prompt_anti_moderator_shield() -> None:
    low = _SYSTEM_PROMPT.lower()
    assert "video editor" in low
    assert "not a content moderator" in low
    assert "disrespectful" in low
    assert "aggressive" in low


def test_ollama_v141_payload_hardening_think_num_ctx_keep_alive_and_strip() -> None:
    blocks = [
        AIEditBlock(1, 0.0, 6.0, "Giris cumlesi.", 10, locked_action=False, action_level="low", has_speech=True),
        AIEditBlock(2, 6.5, 13.0, "Ee sey dur.", 8, locked_action=False, action_level="low", has_speech=True),
        AIEditBlock(3, 13.5, 20.0, "Kapanis cumlesi.", 10, locked_action=False, action_level="low", has_speech=True),
    ]
    fake_think_resp = {
        "message": {
            "content": '<think>Let me analyze these blocks carefully.</think>\n{"drops": [{"id": 2, "reason": "filler"}]}'
        }
    }

    # 1) 4 GB VRAM -> num_ctx=4096, top-level think=False, hardened sampling, <think> stripped, keep_alive=0 in finally
    payloads_4gb: list[dict] = []

    def _fake_urlopen_4gb(req, timeout=240):
        payloads_4gb.append(json.loads(req.data.decode("utf-8")))
        return _fake_http_response(fake_think_resp)

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen_4gb):
        sel_4gb = select_drops_ollama(blocks, aggressiveness="balanced", model_name="qwen2.5:3b", vram_gb=4.0)

    assert sel_4gb.dropped_ids == {2: "filler"}
    assert len(payloads_4gb) == 2
    chunk_p, unload_p = payloads_4gb[0], payloads_4gb[1]
    assert chunk_p["think"] is False
    assert "think" not in chunk_p["options"]
    assert chunk_p["options"]["num_ctx"] == 4096
    assert chunk_p["options"]["temperature"] == 0.2
    assert chunk_p["options"]["top_p"] == 0.8
    assert chunk_p["options"]["top_k"] == 20
    assert chunk_p["options"]["repeat_penalty"] == 1.05
    assert chunk_p["keep_alive"] == "5m"
    assert unload_p["keep_alive"] == 0

    # 2) 6 GB+ VRAM -> num_ctx=8192, and finally still sends keep_alive=0 even when chunk call errors
    payloads_6gb: list[dict] = []

    def _fake_urlopen_err_then_unload(req, timeout=240):
        p = json.loads(req.data.decode("utf-8"))
        payloads_6gb.append(p)
        if p.get("keep_alive") != 0:
            raise TimeoutError("simulated timeout")
        return _fake_http_response({})

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen_err_then_unload):
        sel_6gb = select_drops_ollama(blocks, aggressiveness="balanced", model_name="qwen3.5:4b", vram_gb=6.0)

    assert sel_6gb.windows_kept_failsafe == 1
    assert len(payloads_6gb) == 2
    assert payloads_6gb[0]["options"]["num_ctx"] == 8192
    assert payloads_6gb[0]["think"] is False
    assert payloads_6gb[1]["keep_alive"] == 0


def test_adaptive_action_peaks_quiet_game_loud_fps_dead_and_flat_tracks(tmp_path: Path) -> None:
    """Adaptive action detection works on quiet game tracks (all < -30 dBFS like War Thunder P61-A),
    preserves sharp loud FPS peaks (R6S) without bloating on footsteps, ignores dead/flat tracks,
    and acts as the single source of truth for ai_edit LOCKED: GAME ACTION blocks.
    """
    sr = 16000
    dur = 60
    t = np.linspace(0, dur, dur * sr, endpoint=False, dtype=np.float32)

    # 1) Quiet War Thunder track: -52 dBFS cruise baseline + -38 dBFS combat bursts (ENTIRE track < -30 dBFS!)
    amp_base_quiet = 10.0 ** (-52.0 / 20.0) * np.sqrt(2.0)
    amp_burst_quiet = 10.0 ** (-37.0 / 20.0) * np.sqrt(2.0)
    quiet_game = amp_base_quiet * np.sin(2.0 * np.pi * 110.0 * t)
    for sec in (20, 45):
        quiet_game[sec * sr : sec * sr + int(0.35 * sr)] = amp_burst_quiet * np.sin(
            2.0 * np.pi * 440.0 * t[: int(0.35 * sr)]
        )
    q_energy = analyze_action_peaks(quiet_game, sample_rate=sr)
    assert q_energy["saniye_bazli"][20]["peak_100ms_dbfs"] < -30.0
    assert q_energy["saniye_bazli"][20]["aksiyon_piki"] is True
    assert q_energy["saniye_bazli"][45]["aksiyon_piki"] is True
    assert q_energy["saniye_bazli"][10]["aksiyon_piki"] is False
    assert q_energy["aksiyon_saniye_sayisi"] == 2

    # Verify build_ai_edit_blocks produces LOCKED: GAME ACTION from quiet track peaks
    vid = tmp_path / "quiet_wt.mov"
    words = _make_words(0.0, 6, step=0.45)
    analysis_q = {
        "video_adi": vid.name,
        "video_yolu": str(vid),
        "video_bilgisi": {"sure_sn": float(dur), "fps": 60.0},
        "ses_kanallari": {
            "mikrofon_kanal_no": 2,
            "oyun_kanal_no": 1,
            "ikincil_konusma_kanal_no": None,
            "miks_kanal_no": None,
            "kanallar": [{"kanal_no": 1}, {"kanal_no": 2}],
        },
        "transkript": {"dil": "tr", "kelimeler": words, "segmentler": []},
        "oyun_enerji": q_energy,
    }
    q_blocks = build_ai_edit_blocks(analysis_q)
    locked_q = [b for b in q_blocks if b.locked_action]
    assert len(locked_q) == 2

    # 2) Loud R6S-style track: -46 dBFS ambience + mild -41 dBFS footsteps + -18 dBFS explosion
    amp_amb = 10.0 ** (-46.0 / 20.0) * np.sqrt(2.0)
    amp_step = 10.0 ** (-41.0 / 20.0) * np.sqrt(2.0)
    amp_boom = 10.0 ** (-18.0 / 20.0) * np.sqrt(2.0)
    fps_game = amp_amb * np.sin(2.0 * np.pi * 100.0 * t)
    for sec in range(5, 15):
        fps_game[sec * sr : sec * sr + int(0.3 * sr)] = amp_step * np.sin(
            2.0 * np.pi * 200.0 * t[: int(0.3 * sr)]
        )
    fps_game[35 * sr : 35 * sr + int(0.4 * sr)] = amp_boom * np.sin(
        2.0 * np.pi * 320.0 * t[: int(0.4 * sr)]
    )
    fps_energy = analyze_action_peaks(fps_game, sample_rate=sr)
    assert fps_energy["saniye_bazli"][35]["aksiyon_piki"] is True
    assert all(not fps_energy["saniye_bazli"][s]["aksiyon_piki"] for s in range(5, 15))
    assert fps_energy["aksiyon_saniye_sayisi"] == 1

    # 3) Dead silent (-85 dBFS) and flat constant hum (-50 dBFS) produce 0 action peaks
    dead_track = (10.0 ** (-85.0 / 20.0)) * np.sin(2.0 * np.pi * 60.0 * t)
    flat_track = (10.0 ** (-50.0 / 20.0)) * np.sin(2.0 * np.pi * 120.0 * t)
    assert analyze_action_peaks(dead_track, sample_rate=sr)["aksiyon_saniye_sayisi"] == 0
    assert analyze_action_peaks(flat_track, sample_rate=sr)["aksiyon_saniye_sayisi"] == 0

    # 4) Single source of truth: build_ai_edit_blocks trusts audio_analyzer's aksiyon_piki flag
    analysis_sot = _make_analysis(vid, 30.0, words, mic_track=2, game_track=1, peak_secs=set())
    analysis_sot["oyun_enerji"]["saniye_bazli"][20]["transient_delta_db"] = 14.0
    analysis_sot["oyun_enerji"]["saniye_bazli"][20]["peak_100ms_dbfs"] = -18.0
    analysis_sot["oyun_enerji"]["saniye_bazli"][20]["aksiyon_piki"] = False
    sot_blocks = build_ai_edit_blocks(analysis_sot)
    assert not any(b.locked_action for b in sot_blocks)


def test_ai_edit_blocks_filter_whisper_hallucinations(tmp_path: Path) -> None:
    vid = tmp_path / "r6s_ai.mov"
    words = [
        {"kelime": "Merhaba", "baslangic": 2.0, "bitis": 2.5, "olasilik": 0.96},
        {"kelime": "half", "baslangic": 2.6, "bitis": 2.9, "olasilik": 0.88},
        {"kelime": "hp", "baslangic": 3.0, "bitis": 3.3, "olasilik": 0.84},
        # Ghost clusters that must never become AI Edit blocks
        {"kelime": "OWOUיא", "baslangic": 15.0, "bitis": 20.0, "olasilik": 0.0},
        {"kelime": "muςre", "baslangic": 30.0, "bitis": 30.5, "olasilik": 0.0},
        {"kelime": "bir", "baslangic": 30.6, "bitis": 31.0, "olasilik": 0.04},
        {"kelime": "hissimı", "baslangic": 45.0, "bitis": 45.6, "olasilik": 0.16},
        {"kelime": "tamam", "baslangic": 60.0, "bitis": 60.5, "olasilik": 0.044},
    ]
    analysis = _make_analysis(vid, 70.0, words, mic_track=2, game_track=1)
    blocks = build_ai_edit_blocks(analysis)
    assert len(blocks) == 1
    assert "Merhaba half hp" in blocks[0].text


def test_ai_selection_cache_key_roundtrip_failsafe_and_corruption(tmp_path: Path) -> None:
    vid = tmp_path / "rec.mov"
    vid.write_bytes(b"video-bytes-v1")
    cdir = tmp_path / "cache"

    base_kwargs = dict(
        video_path=vid,
        whisper_lang="tr:tr",
        whisper_model="large-v3",
        ai_engine="ollama",
        ai_model="qwen3.5:4b",
        aggressiveness="balanced",
        edit_note="Girişi koru",
        mic_track=2,
        game_track=1,
        secondary_speech_track=None,
        cache_dir=cdir,
    )
    p_base = build_ai_selection_cache_path(**base_kwargs)
    assert p_base == build_ai_selection_cache_path(**base_kwargs)
    assert p_base.name.startswith("ai_selection_") and p_base.suffix == ".json"

    # Changing any semantic parameter yields a distinct cache path
    assert build_ai_selection_cache_path(**{**base_kwargs, "aggressiveness": "strict"}) != p_base
    assert build_ai_selection_cache_path(**{**base_kwargs, "edit_note": "Başka not"}) != p_base
    assert build_ai_selection_cache_path(**{**base_kwargs, "ai_model": "qwen3:8b"}) != p_base
    assert build_ai_selection_cache_path(**{**base_kwargs, "ai_engine": "gemini"}) != p_base
    assert build_ai_selection_cache_path(**{**base_kwargs, "whisper_model": "medium"}) != p_base
    assert build_ai_selection_cache_path(**{**base_kwargs, "whisper_lang": "en:en"}) != p_base
    assert build_ai_selection_cache_path(**{**base_kwargs, "secondary_speech_track": 3}) != p_base

    # Round-trip healthy selection (preserving Paket A soft-cap telemetry + raw_start_sec)
    healthy = AIEditSelection(
        blocks=[
            AIEditBlock(1, 2.0, 8.0, "Giris.", 4, action_level="mid", speaker_source="mic", raw_start_sec=6.0),
            AIEditBlock(2, 9.0, 15.0, "Eh sey.", 3, locked_action=False, action_level="low"),
        ],
        dropped_ids={2: "filler"},
        windows_total=1,
        windows_processed=1,
        windows_kept_failsafe=0,
        anomaly_windows_rejected=0,
        window_soft_capped_count=1,
        capped_restored_count=0,
        engine="ollama",
    )
    assert save_ai_selection_cache(healthy, p_base) is True
    loaded = load_ai_selection_cache(p_base)
    assert loaded is not None
    assert loaded.dropped_ids == {2: "filler"}
    assert loaded.window_soft_capped_count == 1
    assert loaded.blocks[0].raw_start_sec == 6.0
    assert loaded.blocks[0].speaker_source == "mic"

    # Failsafe / 0-processed selections MUST NOT be cached
    p_bad = cdir / "ai_selection_bad.json"
    failsafe_sel = AIEditSelection(blocks=healthy.blocks, windows_total=2, windows_processed=1, windows_kept_failsafe=1)
    zero_ok_sel = AIEditSelection(blocks=healthy.blocks, windows_total=2, windows_processed=0, windows_kept_failsafe=0)
    assert save_ai_selection_cache(failsafe_sel, p_bad) is False
    assert save_ai_selection_cache(zero_ok_sel, p_bad) is False
    assert not p_bad.exists()

    # Corrupted JSON cache returns None safely
    p_corrupt = cdir / "ai_selection_corrupt.json"
    p_corrupt.write_text("{broken json", encoding="utf-8")
    assert load_ai_selection_cache(p_corrupt) is None

    # Changing video size invalidates cache path
    vid.write_bytes(b"video-bytes-v2-longer")
    assert build_ai_selection_cache_path(**base_kwargs) != p_base
