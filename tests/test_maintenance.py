from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import core.logging_utils as log_utils
from core import prune_analysis_cache
from core.audio_analyzer import probe_media
from core.media_info import detect_is_vfr


def test_pytest_log_isolation_does_not_touch_production_log() -> None:
    prod_path = log_utils._DEFAULT_DIAG_LOG_PATH
    active_path = log_utils.get_diag_log_path()
    assert active_path.resolve() != prod_path.resolve()

    existed_before = prod_path.exists()
    stat_before = (prod_path.stat().st_size, prod_path.stat().st_mtime_ns) if existed_before else None

    log_utils.append_diag_log("pytest_isolation_smoke_line")
    log_utils.append_crash_log("pytest_ctx", "Traceback (most recent call last):\n  RuntimeError: boom")

    assert active_path.is_file()
    content = active_path.read_text(encoding="utf-8")
    assert "pytest_isolation_smoke_line" in content
    assert "crash context=pytest_ctx" in content
    assert "RuntimeError: boom" in content

    if existed_before:
        assert (prod_path.stat().st_size, prod_path.stat().st_mtime_ns) == stat_before
    else:
        assert not prod_path.exists()


def test_diag_log_size_based_rotation_keeps_max_two_backups(tmp_path: Path) -> None:
    rot_log = tmp_path / "klipTakt.log"
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", rot_log),
        mock.patch.object(log_utils, "DEFAULT_MAX_LOG_BYTES", 400),
        mock.patch.object(log_utils, "DEFAULT_LOG_BACKUP_COUNT", 2),
    ):
        log_utils.close_diag_log_handlers()
        for i in range(30):
            log_utils.append_diag_log(f"rotation_entry_{i:02d}_" + ("x" * 50))
        log_utils.close_diag_log_handlers()

    assert rot_log.is_file()
    assert (tmp_path / "klipTakt.log.1").is_file()
    assert (tmp_path / "klipTakt.log.2").is_file()
    assert not (tmp_path / "klipTakt.log.3").exists()
    assert rot_log.stat().st_size <= 500
    assert "rotation_entry_29_" in rot_log.read_text(encoding="utf-8")


def test_prune_analysis_cache_age_lru_and_safety_boundaries(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".cache"
    thumbs_dir = cache_dir / "thumbs"
    thumbs_dir.mkdir(parents=True)

    now_ts = 1_800_000_000.0
    day = 86400.0

    def _make(path: Path, size: int, age_days: float) -> Path:
        path.write_bytes(b"z" * size)
        ts = now_ts - (age_days * day)
        os.utime(path, (ts, ts))
        return path

    old_35d = _make(cache_dir / "old_35d.json", 200, age_days=35.0)
    mid_5d = _make(cache_dir / "mid_5d.json", 600, age_days=5.0)
    fresh_1d = _make(cache_dir / "fresh_1d.json", 600, age_days=1.0)
    active_40d = _make(cache_dir / "active_40d.json", 500, age_days=40.0)
    non_json = _make(cache_dir / "keep_me.txt", 1000, age_days=90.0)
    thumb_old = _make(thumbs_dir / "thumb_old.jpg", 1000, age_days=90.0)
    outside_json = _make(tmp_path / "outside.json", 1000, age_days=90.0)

    deleted_count, deleted_bytes = prune_analysis_cache(
        cache_dir=cache_dir,
        max_age_days=30,
        max_total_bytes=1200,
        protected_paths=[active_40d],
        now_ts=now_ts,
    )

    assert deleted_count == 2
    assert deleted_bytes == 800
    assert not old_35d.exists()
    assert not mid_5d.exists()
    assert fresh_1d.exists()
    assert active_40d.exists()
    assert non_json.exists()
    assert thumb_old.exists()
    assert outside_json.exists()


def test_detect_is_vfr_and_probe_media_propagation(tmp_path: Path) -> None:
    assert detect_is_vfr("60/1", "542/10") is True
    assert detect_is_vfr("30/1", "24/1") is True
    assert detect_is_vfr("30000/1001", "30000/1001") is False
    assert detect_is_vfr("60/1", "5994/100") is False
    assert detect_is_vfr(None, "60/1") is False

    dummy_vid = tmp_path / "clip.mp4"
    dummy_vid.write_bytes(b"0" * 1024)

    def _fake_ffprobe_payload(r_rate: str, avg_rate: str) -> str:
        return json.dumps(
            {
                "format": {"duration": "120.0"},
                "streams": [
                    {
                        "index": 0,
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": 1920,
                        "height": 1080,
                        "r_frame_rate": r_rate,
                        "avg_frame_rate": avg_rate,
                        "time_base": "1/90000",
                    },
                    {
                        "index": 1,
                        "codec_type": "audio",
                        "codec_name": "aac",
                        "sample_rate": "48000",
                        "channels": 2,
                        "bit_rate": "192000",
                    },
                ],
            }
        )

    fake_vfr = mock.Mock(stdout=_fake_ffprobe_payload("60/1", "53/1"))
    fake_cfr = mock.Mock(stdout=_fake_ffprobe_payload("30000/1001", "30000/1001"))

    with (
        mock.patch("core.audio_analyzer.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.audio_analyzer.subprocess.run", side_effect=[fake_vfr, fake_cfr]),
    ):
        res_vfr = probe_media(dummy_vid)
        res_cfr = probe_media(dummy_vid)

    assert res_vfr["video"]["is_vfr"] is True
    assert res_cfr["video"]["is_vfr"] is False
