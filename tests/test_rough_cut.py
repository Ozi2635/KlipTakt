from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np

from core.rough_cut import (
    _compute_keep_zones,
    _filter_whisper_words,
    analyze_video_for_rough_cut,
    build_rough_cut_plan,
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
