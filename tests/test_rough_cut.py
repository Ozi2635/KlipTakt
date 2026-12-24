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
