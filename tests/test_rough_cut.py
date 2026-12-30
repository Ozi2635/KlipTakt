from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np

import pytest

import core.logging_utils as log_utils
from core.rough_cut import (
    CUT_PROFILES,
    RoughCutCandidateSegment,
    _compute_keep_zones,
    _filter_whisper_words,
    analyze_video_for_rough_cut,
    apply_reaction_preroll,
    build_rough_cut_plan,
    resolve_profile_reaction_params,
)
from core.transcriber import TranscriptResult, TranscriptSegment, WordTimestamp


def test_compute_keep_zones_merges_overlaps() -> None:
    drops = [
        (10.0, 20.0, "a", "x"),
        (15.0, 30.0, "b", "y"),
        (50.0, 60.0, "c", "z"),
    ]
    assert _compute_keep_zones(100.0, drops) == [(0.0, 10.0), (30.0, 50.0), (60.0, 100.0)]
    assert _compute_keep_zones(100.0, []) == [(0.0, 100.0)]


def test_filter_whisper_words_dedupes_loops_and_keeps_cjk() -> None:
    words = [
        {"kelime": "ha", "baslangic": 1.0, "bitis": 1.2, "olasilik": 0.9},
        {"kelime": "ha", "baslangic": 1.3, "bitis": 1.5, "olasilik": 0.9},
        {"kelime": "ha", "baslangic": 1.6, "bitis": 1.8, "olasilik": 0.9},
        {"kelime": "ha", "baslangic": 1.9, "bitis": 2.1, "olasilik": 0.9},
        {"kelime": "ha", "baslangic": 2.2, "bitis": 2.4, "olasilik": 0.9},
        # Isolated low-confidence single Latin char -> dropped
        {"kelime": "a", "baslangic": 10.0, "bitis": 10.1, "olasilik": 0.3},
        # Isolated single CJK char -> preserved
        {"kelime": "好", "baslangic": 15.0, "bitis": 15.3, "olasilik": 0.5},
        # Inside drop zone -> dropped
        {"kelime": "kes", "baslangic": 25.0, "bitis": 25.4, "olasilik": 0.95},
    ]
    filtered = _filter_whisper_words(words, [(24.0, 26.0, "drop", "")])
    tokens = [w["kelime"] for w in filtered]
    assert tokens.count("ha") == 2
    assert "a" not in tokens
    assert "好" in tokens
    assert "kes" not in tokens


def test_build_rough_cut_plan_profiles_and_custom_params(tmp_path: Path) -> None:
    analysis = {
        "video_adi": "sample.mp4",
        "video_yolu": str(tmp_path / "sample.mp4"),
        "video_bilgisi": {"sure_sn": 120.0, "fps": 60.0},
        "ses_kanallari": {
            "mikrofon_kanal_no": 2,
            "oyun_kanal_no": 1,
            "miks_kanal_no": None,
            "kanallar": [{}, {}],
        },
        "transkript": {
            "kelimeler": [
                {"kelime": "Merhaba", "baslangic": 10.0, "bitis": 10.5, "olasilik": 0.95},
                {"kelime": "arkadaşlar", "baslangic": 10.6, "bitis": 11.2, "olasilik": 0.96},
                {"kelime": "devam", "baslangic": 14.5, "bitis": 15.0, "olasilik": 0.95},
            ]
        },
        "oyun_enerji": {
            "yuzdelikler": {"peak_100ms_dbfs": {"p90": -20.0}, "rms_dbfs": {"p90": -28.0}},
            "saniye_bazli": [
                {"saniye": 80, "aksiyon_piki": True, "peak_100ms_dbfs": -10.0, "rms_dbfs": -18.0}
            ],
        },
    }
    tight = build_rough_cut_plan(analysis, tmp_path / "tight.json", profile_key="tight")
    relaxed = build_rough_cut_plan(analysis, tmp_path / "relaxed.json", profile_key="relaxed")
    custom = build_rough_cut_plan(
        analysis,
        tmp_path / "custom.json",
        profile_key="tight",
        custom_params={"action_pre": 5.0, "action_post": 5.0},
    )
    # Tight splits the 3.3s gap between speech groups; Relaxed merges them
    assert tight["ozet"]["klip_sayisi"] == 3
    assert relaxed["ozet"]["klip_sayisi"] == 2
    assert relaxed["ozet"]["kaba_kurgu_sure_sn"] > tight["ozet"]["kaba_kurgu_sure_sn"]
    action_clip = next(c for c in custom["klipler"] if c["etiket"] == "Aksiyon")
    assert action_clip["start_sec"] == 75.0
    assert action_clip["end_sec"] == 85.0


def test_build_rough_cut_plan_silent_video_fallback(tmp_path: Path) -> None:
    analysis = {
        "video_adi": "silent.mp4",
        "video_yolu": str(tmp_path / "silent.mp4"),
        "video_bilgisi": {"sure_sn": 30.0},
        "ses_kanallari": {
            "mikrofon_kanal_no": 1,
            "oyun_kanal_no": 1,
            "miks_kanal_no": None,
            "kanallar": [{}],
        },
        "transkript": {"kelimeler": []},
        "oyun_enerji": {"yuzdelikler": {}, "saniye_bazli": []},
    }
    plan = build_rough_cut_plan(analysis, tmp_path / "silent_plan.json")
    assert len(plan["klipler"]) == 1
    assert plan["klipler"][0]["etiket"] == "Kontrol"
    assert plan["klipler"][0]["end_sec"] == 30.0


def test_analyze_video_reuses_shared_transcript_cache(tmp_path: Path) -> None:
    video_file = tmp_path / "demo.mp4"
    video_file.write_bytes(b"fake")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    tr_cache = cache_dir / "transcript_shared.json"
    shared_tr = TranscriptResult(
        video_name="demo.mp4",
        duration_sec=10.0,
        language="tr",
        language_probability=0.98,
        model="large-v3",
        device="cpu",
        segments=[
            TranscriptSegment(
                id=1,
                start=1.0,
                end=2.5,
                text="Merhaba dünya.",
                words=[WordTimestamp("Merhaba", 1.0, 1.6, 0.9), WordTimestamp("dünya.", 1.7, 2.5, 0.95)],
            )
        ],
        checked_with_retry=True,
    )
    shared_tr.save_json(tr_cache)

    fake_probe = {
        "video": {"sure_sn": 10.0, "fps": 60.0},
        "ses_akislari": [{"akis_indeksi": 0, "kanal_no": 1, "ad": "Track1", "channels": 2, "sample_rate": 48000, "bit_rate": 128000}],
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

    def _fake_popen(cmd, **kwargs):
        out_wav = Path(cmd[-1])
        out_wav.write_bytes(b"RIFF")
        proc = mock.Mock()
        proc.poll.return_value = 0
        proc.returncode = 0
        return proc

    zeros = np.zeros(16000, dtype=np.float32)
    with (
        mock.patch("core.rough_cut.CACHE_DIR", cache_dir),
        mock.patch("core.rough_cut.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.rough_cut.probe_media", return_value=fake_probe),
        mock.patch("core.rough_cut.detect_audio_tracks", return_value=fake_tracks),
        mock.patch("core.rough_cut.build_transcript_cache_path", return_value=tr_cache),
        mock.patch("core.rough_cut.subprocess.Popen", side_effect=_fake_popen),
        mock.patch("core.rough_cut.load_wav_as_numpy", return_value=(zeros, 16000)),
        mock.patch("core.rough_cut.WhisperTranscriber") as mock_whisper,
    ):
        cache_path, data = analyze_video_for_rough_cut(video_file, use_cache=True)

    mock_whisper.assert_not_called()
    assert cache_path.is_file()
    assert data["transkript"]["dil"] == "tr"
    assert len(data["transkript"]["kelimeler"]) == 2
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert saved["video_adi"] == "demo.mp4"


def test_detect_audio_tracks_suggests_discord_without_false_mix(tmp_path: Path) -> None:
    from core.audio_analyzer import detect_audio_tracks

    video = tmp_path / "obs3.mp4"
    video.write_bytes(b"v")
    streams = [
        {"akis_indeksi": 0, "kanal_no": 1, "ad": "Mic", "channels": 1, "sample_rate": 48000, "bit_rate": 128000},
        {"akis_indeksi": 1, "kanal_no": 2, "ad": "Game", "channels": 2, "sample_rate": 48000, "bit_rate": 192000},
        {"akis_indeksi": 2, "kanal_no": 3, "ad": "Discord", "channels": 2, "sample_rate": 48000, "bit_rate": 128000},
    ]
    # Distinct peak levels -> NOT an OBS sum/mix track!
    vol_map = {0: (-26.0, -3.5), 1: (-18.0, -1.0), 2: (-29.0, -6.2)}
    with mock.patch("core.audio_analyzer.volumedetect_stream", side_effect=lambda _p, i: vol_map[i]):
        info = detect_audio_tracks(video, streams)
    assert info["miks_kanal_no"] is None
    assert info["onerilen_ikincil_kanal_no"] == 3
    assert info["kanallar"][2]["rol"] == "discord"


def test_build_transcript_cache_path_includes_sorted_secondary_track(tmp_path: Path) -> None:
    from core.transcriber import build_transcript_cache_path

    video = tmp_path / "chat.mp4"
    video.write_bytes(b"fake")
    cache_dir = tmp_path / "cache"
    with mock.patch("core.transcriber.CACHE_DIR", cache_dir):
        p_single = build_transcript_cache_path(video, audio_stream_index=0)
        p_dual_13 = build_transcript_cache_path(video, audio_stream_index=0, secondary_audio_stream_index=2)
        p_dual_31 = build_transcript_cache_path(video, audio_stream_index=2, secondary_audio_stream_index=0)
        p_dual_12 = build_transcript_cache_path(video, audio_stream_index=0, secondary_audio_stream_index=1)
    assert p_single != p_dual_13
    assert p_dual_13 == p_dual_31
    assert p_dual_13 != p_dual_12


def test_rough_cut_dual_speech_union_keeps_discord_when_mic_silent(tmp_path: Path) -> None:
    video = tmp_path / "t1mic_t2game_t3discord.mp4"
    video.write_bytes(b"fake")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    sr = 16000
    dur_sec = 25.0
    n_samples = int(sr * dur_sec)

    mic_silent = np.zeros(n_samples, dtype=np.float32)
    game_silent = np.zeros(n_samples, dtype=np.float32)
    discord_voice = np.zeros(n_samples, dtype=np.float32)
    # Strong friend voice on T3 (Discord) between 10.0s and 15.0s while T1 (Mic) is completely silent
    t_axis = np.arange(int(5.0 * sr), dtype=np.float32) / float(sr)
    discord_voice[int(10.0 * sr) : int(15.0 * sr)] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_axis)

    fake_probe = {
        "video": {"sure_sn": dur_sec, "fps": 60.0},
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
        "onerilen_ikincil_kanal_no": 3,
        "miks_indeks": None,
        "miks_kanal_no": None,
        "kanallar": fake_probe["ses_akislari"],
    }
    popen_cmds: list[list[str]] = []

    def _fake_popen(cmd, **kwargs):
        popen_cmds.append(list(cmd))
        # Write placeholder WAVs for all .wav targets referenced in command
        for arg in cmd:
            if str(arg).endswith(".wav") and ("kliptakt_rc_" in str(arg)):
                p = Path(arg)
                if not p.exists():
                    p.write_bytes(b"RIFF")
        proc = mock.Mock()
        proc.poll.return_value = 0
        proc.returncode = 0
        return proc

    def _fake_load_wav(path: Path):
        name = path.name
        if "sec_speech" in name:
            return discord_voice, sr
        if "game" in name:
            return game_silent, sr
        return mic_silent, sr

    empty_tr = TranscriptResult("x.mp4", dur_sec, "tr", 0.99, "large-v3", "cpu", [], checked_with_retry=True)
    with (
        mock.patch("core.rough_cut.CACHE_DIR", cache_dir),
        mock.patch("core.rough_cut.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.rough_cut.probe_media", return_value=fake_probe),
        mock.patch("core.rough_cut.detect_audio_tracks", return_value=fake_tracks),
        mock.patch("core.rough_cut.build_transcript_cache_path", return_value=cache_dir / "tr_t1_t3.json"),
        mock.patch("core.rough_cut.subprocess.Popen", side_effect=_fake_popen),
        mock.patch("core.rough_cut.load_wav_as_numpy", side_effect=_fake_load_wav),
        mock.patch("core.rough_cut.WhisperTranscriber") as mock_whisper,
    ):
        mock_whisper.return_value.transcribe_numpy.return_value = empty_tr
        _, analysis = analyze_video_for_rough_cut(
            video,
            mic_track=1,
            game_track=2,
            secondary_speech_track=3,
            use_cache=False,
        )

    assert any("amix=inputs=2" in " ".join(c) and "normalize=0" in " ".join(c) for c in popen_cmds)
    union_active = analysis["sessizlikler"]["aktif_konusma_araliklari"]
    assert any(a["baslangic"] <= 10.5 and a["bitis"] >= 14.5 for a in union_active)

    plan = build_rough_cut_plan(analysis, tmp_path / "plan3.json", profile_key="tight")
    assert plan["ses_kanallari"]["ikincil_konusma_kanal_no"] == 3
    assert any(c["start_sec"] <= 10.5 and c["end_sec"] >= 14.5 for c in plan["klipler"])
    assert any("Speech activity" in c["sebep"] for c in plan["klipler"])


def test_cut_profiles_padding_preroll_and_zero_word_mic_noise_filter(tmp_path: Path) -> None:
    from core.rough_cut import CUT_PROFILES

    assert CUT_PROFILES["tight"].pad_start >= 0.45 and CUT_PROFILES["tight"].pad_end >= 0.55
    assert CUT_PROFILES["balanced"].pad_start >= 0.45 and CUT_PROFILES["balanced"].pad_end >= 0.55
    assert CUT_PROFILES["relaxed"].pad_start >= 0.45 and CUT_PROFILES["relaxed"].pad_end >= 0.55
    for key, exp_gap in (("tight", 2.0), ("balanced", 3.5), ("relaxed", 5.0)):
        assert CUT_PROFILES[key].merge_gap == exp_gap
        assert CUT_PROFILES[key].action_pre == 5.5
        assert CUT_PROFILES[key].action_post == 2.5

    analysis = {
        "video_adi": "noise.mp4",
        "video_yolu": str(tmp_path / "noise.mp4"),
        "video_bilgisi": {"sure_sn": 60.0},
        "ses_kanallari": {
            "mikrofon_kanal_no": 1,
            "oyun_kanal_no": 2,
            "miks_kanal_no": None,
            "kanallar": [{}, {}],
        },
        "transkript": {
            "kelimeler": [
                {"kelime": "Gercek", "baslangic": 10.0, "bitis": 10.5, "olasilik": 0.95},
                {"kelime": "konusma.", "baslangic": 10.6, "bitis": 11.2, "olasilik": 0.96},
            ]
        },
        "sessizlikler": {
            "aktif_konusma_araliklari": [
                {"baslangic": 0.0, "bitis": 50.0, "sure": 50.0},  # overlapping raw RMS dip-noise must not bloat clip
                {"baslangic": 35.0, "bitis": 37.5, "sure": 2.5},  # isolated 0-word noise
            ]
        },
        "oyun_enerji": {"yuzdelikler": {}, "saniye_bazli": []},
    }
    plan = build_rough_cut_plan(analysis, tmp_path / "noise_plan.json", profile_key="tight")
    assert len(plan["klipler"]) == 1
    assert plan["klipler"][0]["start_sec"] == 9.55
    assert plan["klipler"][0]["end_sec"] == 11.75


def _make_speech_analysis(
    tmp_path: Path,
    video_name: str,
    duration_sec: float,
    word_blocks: list[tuple[str, float, float]],
    peak_seconds: list[int] | None = None,
) -> dict:
    peaks = set(peak_seconds or [])
    max_sec = max(1, int(duration_sec))
    return {
        "video_adi": video_name,
        "video_yolu": str(tmp_path / video_name),
        "video_bilgisi": {
            "sure_sn": duration_sec,
            "genislik": 1920,
            "yukseklik": 1080,
            "fps": 60.0,
            "fps_num": 60,
            "fps_den": 1,
        },
        "ses_kanallari": {
            "mikrofon_kanal_no": 1,
            "oyun_kanal_no": 2,
            "ikincil_konusma_kanal_no": None,
            "miks_kanal_no": None,
            "kanallar": [{"kanal_no": 1, "channels": 1, "sample_rate": 48000}],
        },
        "transkript": {
            "kelimeler": [
                {"kelime": txt, "baslangic": s, "bitis": e, "olasilik": 0.96}
                for txt, s, e in word_blocks
            ]
        },
        "oyun_enerji": {
            "yuzdelikler": {"peak_100ms_dbfs": {"p90": -20.0}, "rms_dbfs": {"p90": -28.0}},
            "saniye_bazli": [
                {
                    "saniye": sec,
                    "aksiyon_piki": sec in peaks,
                    "peak_100ms_dbfs": -8.0 if sec in peaks else -50.0,
                    "rms_dbfs": -16.0 if sec in peaks else -55.0,
                }
                for sec in range(max_sec)
            ],
        },
    }


def test_reaction_preroll_fluent_chat_no_bloat(tmp_path: Path) -> None:
    """1. Fluent chat test: 1.0s, 3.0s, and 6.5s pauses between speech blocks must NEVER trigger
    reaction pre-roll; standard narrow pad_start (0.45s in tight) is preserved.
    """
    # Blocks separated by 1.0s (4.0->5.0), 3.0s (7.0->10.0), and 6.5s (12.0->18.5)
    segs = [
        RoughCutCandidateSegment(1.55, 4.55, "speech", raw_start_sec=2.0, raw_end_sec=4.0),
        RoughCutCandidateSegment(4.55, 7.55, "speech", raw_start_sec=5.0, raw_end_sec=7.0),
        RoughCutCandidateSegment(9.55, 12.55, "speech", raw_start_sec=10.0, raw_end_sec=12.0),
        RoughCutCandidateSegment(18.05, 20.55, "speech", raw_start_sec=18.5, raw_end_sec=20.0),
    ]
    res = apply_reaction_preroll(segs, reaction_silence_threshold_sec=8.0, reaction_preroll_sec=4.0)
    assert res.triggered_count == 0
    assert res.rescued_sec == 0.0
    assert res.intervals[-1][0] == pytest.approx(18.05)  # 6.5s gap stays at 18.5 - 0.45 = 18.05

    analysis = _make_speech_analysis(
        tmp_path,
        "chat.mp4",
        duration_sec=30.0,
        word_blocks=[
            ("Selam", 2.0, 4.0),
            ("devam", 5.0, 7.0),     # 1.0s silence
            ("evet", 10.0, 12.0),    # 3.0s silence
            ("aynen", 18.5, 20.0),   # 6.5s silence (< 8.0s)
        ],
    )
    with mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"):
        plan = build_rough_cut_plan(analysis, tmp_path / "chat_plan.json", profile_key="tight")
    assert plan["ozet"]["tepki_on_payi_tetikleme"] == 0
    last_clip = plan["klipler"][-1]
    assert last_clip["start_sec"] == pytest.approx(18.5 - 0.45)


def test_reaction_preroll_triggers_after_8s_and_15s_silence_and_logs(tmp_path: Path) -> None:
    """2. Long-silence reaction test: exact 8.0s and 15.0s silences trigger reaction_preroll_sec (4.0s)
    and emit a single-line diagnostic summary log with trigger count and rescued seconds.
    """
    # Block 1: 2.0..4.0
    # Block 2: 12.0..14.0 (exact 8.0s silence -> opens back 4.0s to 8.0s)
    # Block 3: 29.0..31.0 (15.0s silence -> opens back 4.0s to 25.0s)
    analysis = _make_speech_analysis(
        tmp_path,
        "dive_bomb.mp4",
        duration_sec=40.0,
        word_blocks=[
            ("Başlıyoruz.", 2.0, 4.0),
            ("Ağzına_attım!", 12.0, 14.0),
            ("Yamulttum!", 29.0, 31.0),
        ],
    )
    diag_log = tmp_path / "klipTakt.log"
    with mock.patch.object(log_utils, "DIAG_LOG_PATH", diag_log):
        plan = build_rough_cut_plan(analysis, tmp_path / "dive_plan.json", profile_key="balanced")

    assert plan["ozet"]["tepki_on_payi_tetikleme"] == 2
    # Each trigger rescued (4.0 - 0.55) = 3.45s -> total 6.90s rescued
    assert plan["ozet"]["tepki_on_payi_kurtarilan_sn"] == pytest.approx(6.90, abs=0.02)

    # Clip 1: 2.0 - 0.55 = 1.45 .. 4.65; Clip 2: 12.0 - 4.0 = 8.00 .. 14.65 (gap 3.35 < balanced merge_gap 3.5 -> merged 1.45..14.65 or check tight/intervals)
    # Let's also verify exact unmerged starts via apply_reaction_preroll and tight/balanced starts:
    direct = apply_reaction_preroll(
        [
            RoughCutCandidateSegment(1.45, 4.65, "speech", raw_start_sec=2.0, raw_end_sec=4.0),
            RoughCutCandidateSegment(11.45, 14.65, "speech", raw_start_sec=12.0, raw_end_sec=14.0),
            RoughCutCandidateSegment(28.45, 31.65, "speech", raw_start_sec=29.0, raw_end_sec=31.0),
        ],
        reaction_silence_threshold_sec=8.0,
        reaction_preroll_sec=4.0,
    )
    assert direct.triggered_count == 2
    assert direct.intervals[1][0] == pytest.approx(8.0)   # 12.0 - 4.0
    assert direct.intervals[2][0] == pytest.approx(25.0)  # 29.0 - 4.0
    assert plan["klipler"][-1]["start_sec"] == pytest.approx(25.0)

    log_txt = diag_log.read_text(encoding="utf-8")
    assert "rough_cut_reaction_preroll video=dive_bomb.mp4 profile=balanced triggered=2 rescued_sec=6.90" in log_txt


def test_reaction_preroll_record_start_protection_first_segment(tmp_path: Path) -> None:
    """3. Record-start protection: when the very first speech begins at t=14.0s (no prior kept segment),
    reaction pre-roll must NOT trigger or pull in 4s of OBS startup dead air.
    """
    analysis = _make_speech_analysis(
        tmp_path,
        "late_start.mp4",
        duration_sec=30.0,
        word_blocks=[("İlk_cümle", 14.0, 16.5)],
    )
    with mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"):
        plan = build_rough_cut_plan(analysis, tmp_path / "late_plan.json", profile_key="balanced")

    assert plan["ozet"]["tepki_on_payi_tetikleme"] == 0
    assert len(plan["klipler"]) == 1
    assert plan["klipler"][0]["start_sec"] == pytest.approx(14.0 - 0.55)  # 13.45, NOT 10.0!


def test_reaction_preroll_game_action_priority_and_overlap_guard(tmp_path: Path) -> None:
    """4. Game-action priority & overlap clamp:
    - If a game-action block ends 1.5s before speech, gap < 8.0s so no redundant extension occurs.
    - Even with custom aggressive parameters, new_start never crosses prev_kept_end or 0.0.
    """
    # Speech 1: 1.0..3.0; Game action peak @ 16s -> kept action [10.5..18.5]; Speech 2 @ 20.0..22.0 (1.5s after action end!)
    segs = [
        RoughCutCandidateSegment(0.45, 3.65, "speech", raw_start_sec=1.0, raw_end_sec=3.0),
        RoughCutCandidateSegment(10.5, 18.5, "action", raw_start_sec=10.5, raw_end_sec=18.5),
        RoughCutCandidateSegment(19.45, 22.65, "speech", raw_start_sec=20.0, raw_end_sec=22.0),
    ]
    res = apply_reaction_preroll(segs, reaction_silence_threshold_sec=8.0, reaction_preroll_sec=4.0)
    assert res.triggered_count == 0
    assert res.intervals[2][0] == pytest.approx(19.45)

    # Overlap safety when custom preroll (12.0s) > gap (8.5s): clamped strictly to prev_kept_end (4.65s)
    clamp_res = apply_reaction_preroll(
        [
            RoughCutCandidateSegment(1.45, 4.65, "speech", raw_start_sec=2.0, raw_end_sec=4.0),
            RoughCutCandidateSegment(11.95, 14.65, "speech", raw_start_sec=12.5, raw_end_sec=14.0),
        ],
        reaction_silence_threshold_sec=8.0,
        reaction_preroll_sec=12.0,
    )
    assert clamp_res.triggered_count == 1
    assert clamp_res.intervals[1][0] == pytest.approx(4.65)
    assert all(0.0 <= s < e for s, e in clamp_res.intervals)


def test_reaction_preroll_profiles_and_multiclip_local_zero_isolation(tmp_path: Path) -> None:
    """5. Profile defaults (tight=3.0s, balanced=4.0s, relaxed=4.5s, standalone=8.0/4.0s)
    and Multi-Clip per-clip [0, clip_duration] isolation (Clip 1 end never leaks into Clip 2).
    """
    from core.pipeline import MultiClipRoughCutConfig, run_multi_clip_rough_cut_pipeline

    assert resolve_profile_reaction_params(None) == (8.0, 4.0)
    assert resolve_profile_reaction_params("tight") == (8.0, 3.0)
    assert resolve_profile_reaction_params("balanced") == (8.0, 4.0)
    assert resolve_profile_reaction_params("relaxed") == (8.0, 4.5)
    assert CUT_PROFILES["tight"].reaction_preroll_sec == 3.0
    assert CUT_PROFILES["balanced"].reaction_preroll_sec == 4.0
    assert CUT_PROFILES["relaxed"].reaction_preroll_sec == 4.5

    analysis_single = _make_speech_analysis(
        tmp_path,
        "prof.mp4",
        duration_sec=35.0,
        word_blocks=[("Bir", 1.0, 2.5), ("Tepki!", 20.0, 22.0)],
    )
    with mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"):
        p_tight = build_rough_cut_plan(analysis_single, tmp_path / "p_tight.json", profile_key="tight")
        p_bal = build_rough_cut_plan(analysis_single, tmp_path / "p_bal.json", profile_key="balanced")
        p_rel = build_rough_cut_plan(analysis_single, tmp_path / "p_rel.json", profile_key="relaxed")

    assert p_tight["klipler"][-1]["start_sec"] == pytest.approx(20.0 - 3.0)
    assert p_bal["klipler"][-1]["start_sec"] == pytest.approx(20.0 - 4.0)
    assert p_rel["klipler"][-1]["start_sec"] == pytest.approx(20.0 - 4.5)

    # Multi-Clip isolation:
    # Clip 1 (30s): ends speech at 5.0s (leaving 25s trailing silence at end of Clip 1).
    # Clip 2 (30s): first speech starts at 11.0s (record-start guard MUST hold -> 11.0 - 0.55 = 10.45s, NOT 7.0s!),
    #               second speech starts at 24.0s after 11.5s silence in Clip 2 -> triggers 24.0 - 4.0 = 20.0s!
    c1 = tmp_path / "mc_1.mp4"
    c2 = tmp_path / "mc_2.mp4"
    c1.write_bytes(b"1111")
    c2.write_bytes(b"222222")

    data_map = {
        "mc_1.mp4": _make_speech_analysis(tmp_path, "mc_1.mp4", 30.0, [("Klip1", 2.0, 5.0)]),
        "mc_2.mp4": _make_speech_analysis(
            tmp_path,
            "mc_2.mp4",
            30.0,
            [("Klip2_Bas", 11.0, 12.5), ("Klip2_Tepki", 24.0, 26.0)],
        ),
    }

    captured_entries: list = []

    def _spy_davinci(clip_entries, output_fcpxml_path, **kwargs):
        captured_entries.extend(clip_entries)
        output_fcpxml_path.parent.mkdir(parents=True, exist_ok=True)
        output_fcpxml_path.write_text("<fcpxml/>", encoding="utf-8")
        return output_fcpxml_path, {}

    cfg = MultiClipRoughCutConfig(
        clip_paths=[c1, c2],
        output_dir=tmp_path / "mc_out",
        project_name="mc_test",
        editor_format="davinci",
        cut_profile="balanced",
    )
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"),
        mock.patch("core.pipeline.CACHE_DIR", tmp_path / "cache"),
        mock.patch(
            "core.pipeline.analyze_video_for_rough_cut",
            side_effect=lambda video_path, **kw: (tmp_path / "a.json", data_map[video_path.name]),
        ),
        mock.patch("core.pipeline.export_multiclip_davinci_fcpxml", side_effect=_spy_davinci),
    ):
        run_multi_clip_rough_cut_pipeline(cfg)

    assert len(captured_entries) == 2
    clip2_segs = captured_entries[1].segments
    assert len(clip2_segs) == 2
    # Clip 2's 1st speech isolated from Clip 1's end -> standard 0.55s pad_start (10.45s)
    assert clip2_segs[0]["start_sec"] == pytest.approx(11.0 - 0.55)
    # Clip 2's 2nd speech triggered 4.0s reaction pre-roll (20.0s)
    assert clip2_segs[1]["start_sec"] == pytest.approx(24.0 - 4.0)
    for entry in captured_entries:
        for seg in entry.segments:
            assert 0.0 <= seg["start_sec"] < seg["end_sec"] <= 30.0


def test_whisper_hallucination_filter_removes_r6s_ghosts_and_keeps_valid_callouts(
    tmp_path: Path,
) -> None:
    """Real R6S ghost hallucinations (foreign script, zero-duration loops, ultra-low prob)
    are removed cleanly while English gaming callouts and Kontrol-band speech survive.
    """
    words = [
        # 1) Valid Turkish + English gaming callout (must survive)
        {"kelime": "burada", "baslangic": 5.0, "bitis": 5.4, "olasilik": 0.48},
        {"kelime": "nice", "baslangic": 5.5, "bitis": 5.9, "olasilik": 0.49},
        {"kelime": "half", "baslangic": 6.0, "bitis": 6.3, "olasilik": 0.85},
        {"kelime": "hp", "baslangic": 6.4, "bitis": 6.7, "olasilik": 0.82},
        {"kelime": "push", "baslangic": 6.8, "bitis": 7.1, "olasilik": 0.90},
        # 2) Valid Kontrol-band single callout 'stairs' (p=0.291 -> must survive)
        {"kelime": "stairs", "baslangic": 15.0, "bitis": 15.5, "olasilik": 0.291},
        # 3) Ghost: 'burayı tur OWOUיא' (Hebrew script + ultra-low prob -> dropped)
        {"kelime": "burayı", "baslangic": 30.0, "bitis": 33.6, "olasilik": 0.265},
        {"kelime": "tur", "baslangic": 33.7, "bitis": 34.1, "olasilik": 0.0},
        {"kelime": "OWOUיא", "baslangic": 36.8, "bitis": 42.8, "olasilik": 0.0},
        # 4) Ghost: '24 ayı, ayı, ayı, ay shoes mi找 Audio ay×10 Eu' (CJK + 0-dur loop -> dropped)
        {"kelime": "24", "baslangic": 60.0, "bitis": 61.3, "olasilik": 0.0},
        {"kelime": "ayı,", "baslangic": 61.6, "bitis": 61.9, "olasilik": 0.057},
        {"kelime": "ayı,", "baslangic": 62.1, "bitis": 62.1, "olasilik": 0.871},
        {"kelime": "shoes", "baslangic": 62.1, "bitis": 62.1, "olasilik": 0.0},
        {"kelime": "mi找", "baslangic": 62.1, "bitis": 62.5, "olasilik": 0.001},
        {"kelime": "Audio", "baslangic": 62.5, "bitis": 62.5, "olasilik": 0.0},
        *[
            {"kelime": "ay", "baslangic": 62.5, "bitis": 62.5, "olasilik": 0.95}
            for _ in range(10)
        ],
        {"kelime": "Eu", "baslangic": 62.5, "bitis": 62.5, "olasilik": 0.0},
        # 5) Ghost: 'muςre bir' (Greek ς + p=0.023 -> dropped)
        {"kelime": "muςre", "baslangic": 80.0, "bitis": 80.5, "olasilik": 0.0},
        {"kelime": "bir", "baslangic": 80.6, "bitis": 81.2, "olasilik": 0.045},
        # 6) Ghost: 'hissimı' (p=0.160, isolated -> dropped)
        {"kelime": "hissimı", "baslangic": 95.0, "bitis": 95.8, "olasilik": 0.160},
        # 7) Ghost: 'tamam' (p=0.044, isolated -> dropped)
        {"kelime": "tamam", "baslangic": 110.0, "bitis": 110.7, "olasilik": 0.044},
        # 8) Valid Kontrol-band phrase with anchor word ('görmedim tamam' avg=0.179, max=0.355 -> survives)
        {"kelime": "görmedim", "baslangic": 125.0, "bitis": 125.5, "olasilik": 0.355},
        {"kelime": "tamam", "baslangic": 125.6, "bitis": 126.0, "olasilik": 0.003},
    ]

    filtered = _filter_whisper_words(words, [], language="tr")
    kept_tokens = [w["kelime"] for w in filtered]

    for expected in ("burada", "nice", "half", "hp", "push", "stairs", "görmedim"):
        assert expected in kept_tokens
    for ghost in ("OWOUיא", "mi找", "shoes", "Audio", "ay", "muςre", "hissimı", "tur"):
        assert ghost not in kept_tokens
    # Isolated 110s 'tamam' was dropped, only the 125.6s 'tamam' next to 'görmedim' survived
    assert [w["baslangic"] for w in filtered if w["kelime"] == "tamam"] == [125.6]

    # End-to-end Rough Cut plan: ghost clusters produce 0 clips & 0 phantom pre-rolls
    analysis = {
        "video_adi": "r6s.mov",
        "video_yolu": str(tmp_path / "r6s.mov"),
        "video_bilgisi": {"sure_sn": 140.0, "fps": 60.0},
        "ses_kanallari": {
            "mikrofon_kanal_no": 2,
            "oyun_kanal_no": 1,
            "miks_kanal_no": None,
            "kanallar": [{}, {}],
        },
        "transkript": {"dil": "tr", "kelimeler": words},
        "oyun_enerji": {"yuzdelikler": {}, "saniye_bazli": []},
    }
    with mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"):
        plan = build_rough_cut_plan(analysis, tmp_path / "r6s_plan.json", profile_key="tight")

    assert len(plan["klipler"]) == 3  # 5s callout, 15s 'stairs', 125s 'görmedim tamam'
    all_reasons = " ".join(c["sebep"] for c in plan["klipler"])
    assert "OWOU" not in all_reasons
    assert "hissimı" not in all_reasons
    assert "muςre" not in all_reasons
    assert "mi找" not in all_reasons


def test_whisper_hallucination_filter_multilingual_script_rules() -> None:
    # Russian keeps Cyrillic + Latin callouts, rejects Hebrew/CJK
    ru_words = [
        {"kelime": "Пушим", "baslangic": 1.0, "bitis": 1.5, "olasilik": 0.92},
        {"kelime": "push", "baslangic": 1.6, "bitis": 2.0, "olasilik": 0.85},
        {"kelime": "שלום", "baslangic": 10.0, "bitis": 10.5, "olasilik": 0.10},
    ]
    ru_kept = [w["kelime"] for w in _filter_whisper_words(ru_words, [], language="ru")]
    assert ru_kept == ["Пушим", "push"]

    # Chinese keeps CJK + Latin acronyms, rejects Cyrillic/Hebrew
    zh_words = [
        {"kelime": "打中了", "baslangic": 1.0, "bitis": 1.6, "olasilik": 0.91},
        {"kelime": "GG", "baslangic": 1.7, "bitis": 2.0, "olasilik": 0.88},
        {"kelime": "привет", "baslangic": 10.0, "bitis": 10.5, "olasilik": 0.10},
    ]
    zh_kept = [w["kelime"] for w in _filter_whisper_words(zh_words, [], language="zh")]
    assert zh_kept == ["打中了", "GG"]
