from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from core.shorts_montage import (
    GAME_DETECTORS,
    GenericGameDetector,
    MontageHit,
    WarThunderGameDetector,
    _MONTAGE_TEMPLATES,
    _merge_rapid_kills,
    _snap_clip_to_word_boundaries,
    build_montage_sequences,
    build_short_nle_plan,
    classify_vehicle_from_frame,
    get_game_detector,
)
from core.transcriber import TranscriptResult, TranscriptSegment, WordTimestamp


def _make_textured_frame(seed: int, shift: int = 0) -> np.ndarray:
    """Create a realistic textured gameplay-like frame with rich luma edges and neutral palette."""
    yy, xx = np.mgrid[0:180, 0:320]
    pattern = (((xx + shift) // 16 + (yy + shift // 2) // 16) % 2).astype(np.uint8)
    fine = (((xx + shift) // 8) % 2).astype(np.uint8)
    delta = (seed % 40)
    base_r = np.clip(70 + pattern * 80 + fine * 20 + delta, 0, 255).astype(np.uint8)
    base_g = np.clip(75 + pattern * 85 + fine * 20 + delta, 0, 255).astype(np.uint8)
    base_b = np.clip(80 + pattern * 90 + fine * 20 + delta, 0, 255).astype(np.uint8)
    return np.stack([base_r, base_g, base_b], axis=2)


def test_game_detector_registry_and_templates() -> None:
    assert "generic" in GAME_DETECTORS
    assert "war_thunder" in GAME_DETECTORS
    assert isinstance(get_game_detector("generic"), GenericGameDetector)
    assert isinstance(get_game_detector("war_thunder"), WarThunderGameDetector)
    assert isinstance(get_game_detector("nonexistent"), GenericGameDetector)
    for tpl in _MONTAGE_TEMPLATES.values():
        assert "warthunder" not in tpl["tags"].lower()


def test_generic_detector_rejects_static_and_confirms_motion(tmp_path: Path) -> None:
    video = tmp_path / "game.mp4"
    video.write_bytes(b"fake")
    det = GenericGameDetector()

    static_frames = [np.full((180, 320, 3), 80, dtype=np.uint8) for _ in range(6)]
    with mock.patch("core.shorts_montage._decode_candidate_rgb_frames", return_value=(10.0, static_frames, 320, 180)):
        ts, veh = det.inspect_candidate(video, 14.0, 1920, 1080)
    assert ts is None and veh == "generic"

    dyn_frames = [_make_textured_frame(seed=i * 35, shift=i * 12) for i in range(6)]
    with mock.patch("core.shorts_montage._decode_candidate_rgb_frames", return_value=(10.0, dyn_frames, 320, 180)):
        ts2, veh2 = det.inspect_candidate(video, 14.0, 1920, 1080)
    assert ts2 is not None and veh2 == "generic"


def test_generic_detector_rejects_tab_spike_flashbang_menu_red_death_and_smoke(tmp_path: Path) -> None:
    video = tmp_path / "cs2.mp4"
    video.write_bytes(b"fake")
    det = GenericGameDetector()

    # 1. Single-frame TAB/menu spike inside static frames (median motion stays ~0)
    base = _make_textured_frame(seed=10, shift=0)
    tab_spike = [_make_textured_frame(seed=10, shift=0) for _ in range(6)]
    tab_spike[3] = np.full((180, 320, 3), 240, dtype=np.uint8)
    with mock.patch("core.shorts_montage._decode_candidate_rgb_frames", return_value=(10.0, tab_spike, 320, 180)):
        assert det.inspect_candidate(video, 14.0, 1920, 1080) == (None, "generic")

    # 2. Flashbang white screen (>= 35% of frames)
    flash_frames = [
        np.full((180, 320, 3), 248, dtype=np.uint8) if i in (2, 3, 4) else _make_textured_frame(i * 40, i * 14)
        for i in range(6)
    ]
    with mock.patch("core.shorts_montage._decode_candidate_rgb_frames", return_value=(10.0, flash_frames, 320, 180)):
        assert det.inspect_candidate(video, 14.0, 1920, 1080) == (None, "generic")

    # 3. Dark TAB scoreboard / buy menu overlay (>= 35% of frames)
    dark_overlay = np.full((180, 320, 3), 28, dtype=np.uint8)
    dark_frames = [
        dark_overlay if i in (1, 2, 3) else _make_textured_frame(i * 40, i * 14)
        for i in range(6)
    ]
    with mock.patch("core.shorts_montage._decode_candidate_rgb_frames", return_value=(10.0, dark_frames, 320, 180)):
        assert det.inspect_candidate(video, 14.0, 1920, 1080) == (None, "generic")

    # 4. Red death / damage screen (>= 35% of frames)
    red_frame = np.full((180, 320, 3), (200, 35, 35), dtype=np.uint8)
    red_frames = [
        red_frame if i in (2, 3, 4) else _make_textured_frame(i * 40, i * 14)
        for i in range(6)
    ]
    with mock.patch("core.shorts_montage._decode_candidate_rgb_frames", return_value=(10.0, red_frames, 320, 180)):
        assert det.inspect_candidate(video, 14.0, 1920, 1080) == (None, "generic")

    # 5. Flat gray smoke / wall screen (>= 35% of frames)
    smoke = np.full((180, 320, 3), 130, dtype=np.uint8)
    smoke_frames = [
        smoke if i in (1, 2, 3) else _make_textured_frame(i * 40, i * 14)
        for i in range(6)
    ]
    with mock.patch("core.shorts_montage._decode_candidate_rgb_frames", return_value=(10.0, smoke_frames, 320, 180)):
        assert det.inspect_candidate(video, 14.0, 1920, 1080) == (None, "generic")


def test_montage_excludes_sponsor_and_commercial_windows() -> None:
    tr = TranscriptResult(
        video_name="cs2.mp4",
        duration_sec=140.0,
        language="en",
        language_probability=0.99,
        model="large-v3",
        device="cpu",
        segments=[
            TranscriptSegment(1, 5.0, 20.0, "Use promo code on PirateSwap for fast cash!"),
            TranscriptSegment(2, 32.0, 39.0, "Make a deposit now and get a huge bonus!"),
            TranscriptSegment(3, 60.0, 68.0, "Nice headshot mid!"),
            TranscriptSegment(4, 80.0, 88.0, "He is rotating site!"),
            TranscriptSegment(5, 100.0, 108.0, "Clutch round victory!"),
        ],
    )
    peaks = {12, 35, 64, 84, 104}
    energy = {
        "saniye_bazli": [
            {
                "saniye": s,
                "aksiyon_piki": s in peaks,
                "peak_100ms_dbfs": -8.0 if s in peaks else -50.0,
            }
            for s in range(140)
        ]
    }
    seqs = build_montage_sequences(
        Path("missing.mp4"),
        energy,
        tr,
        1920,
        1080,
        140.0,
        enable_visual_check=False,
        game_profile="generic",
    )
    assert seqs
    for h in seqs[0].hits:
        assert not (h.start_sec <= 22.0 and h.end_sec >= 5.0)
        assert not (h.start_sec <= 41.0 and h.end_sec >= 30.0)


def test_montage_generic_strict_chronological_and_cohesive_durations() -> None:
    peaks = {10, 22, 40, 65, 90, 115, 145, 165}
    energy = {
        "saniye_bazli": [
            {
                "saniye": s,
                "aksiyon_piki": s in peaks,
                "peak_100ms_dbfs": (
                    -2.0 if s == 145 else (-10.0 if s in peaks else -50.0)
                ),
            }
            for s in range(180)
        ]
    }
    seqs = build_montage_sequences(
        Path("missing.mp4"),
        energy,
        None,
        1920,
        1080,
        180.0,
        target_min_sec=35.0,
        target_max_sec=50.0,
        enable_visual_check=False,
        game_profile="generic",
    )
    assert seqs
    for seq in seqs:
        assert len(seq.hits) <= 7
        for i in range(len(seq.hits) - 1):
            assert seq.hits[i].start_sec <= seq.hits[i + 1].start_sec
        for h in seq.hits:
            assert 5.5 <= h.duration_sec <= 9.0


def test_war_thunder_detector_banner_and_vehicle_classifier(tmp_path: Path) -> None:
    # Tank signature: slate-blue panel bottom-left
    tank_frame = np.zeros((180, 320, 3), dtype=np.uint8)
    tank_frame[int(180 * 0.70) : int(180 * 0.95), int(320 * 0.015) : int(320 * 0.165)] = (70, 95, 130)
    assert classify_vehicle_from_frame(tank_frame) == "tank"

    plane_frame = np.full((180, 320, 3), 180, dtype=np.uint8)
    assert classify_vehicle_from_frame(plane_frame) == "plane"

    # Temporal-delta red kill banner appearing at frame 5
    frames = [np.full((180, 320, 3), 100 + i * 8, dtype=np.uint8) for i in range(6)]
    # Paint salmon-red horizontal banner inside y: 12%..30%, x: 33%..67%
    frames[5][30:38, 120:200] = (230, 80, 80)
    video = tmp_path / "wt.mp4"
    video.write_bytes(b"fake")
    det = WarThunderGameDetector()
    with mock.patch("core.shorts_montage._decode_candidate_rgb_frames", return_value=(10.0, frames, 320, 180)):
        ts, veh = det.inspect_candidate(video, 14.0, 1920, 1080)
    assert ts == 12.5
    assert veh in ("plane", "tank", "unknown")


def test_merge_rapid_kills_and_word_snap() -> None:
    hits = [
        MontageHit(10.0, 13.0, 12.0, 1.0, True, "Kill", "k1", "plane", 1),
        MontageHit(12.5, 15.5, 14.5, 1.2, True, "Kill", "k2", "plane", 1),
        MontageHit(30.0, 33.0, 32.0, 0.9, True, "Kill", "k3", "tank", 1),
    ]
    merged = _merge_rapid_kills(hits, max_gap_sec=4.0)
    assert len(merged) == 2
    assert merged[0].label == "Multi-Kill"
    assert merged[0].kill_count == 2

    words = [
        WordTimestamp("Hello", 9.6, 10.2),
        WordTimestamp("world.", 10.3, 10.8),
        WordTimestamp("Boom!", 12.8, 13.4),
    ]
    s_new, e_new = _snap_clip_to_word_boundaries(10.0, 13.0, words, 20.0)
    assert s_new <= 9.6
    assert e_new >= 13.4


def test_build_montage_sequences_generic_vs_war_thunder() -> None:
    energy = {
        "saniye_bazli": [
            {
                "saniye": s,
                "aksiyon_piki": s in (5, 15, 25, 35, 45, 55),
                "peak_100ms_dbfs": -10.0 if s in (5, 15, 25, 35, 45, 55) else -50.0,
            }
            for s in range(60)
        ]
    }
    generic = build_montage_sequences(Path("missing.mp4"), energy, None, 1920, 1080, 60.0, enable_visual_check=False, game_profile="generic")
    wt = build_montage_sequences(Path("missing.mp4"), energy, None, 1920, 1080, 60.0, enable_visual_check=False, game_profile="war_thunder")
    assert generic and "warthunder" not in generic[0].description.lower()
    assert wt and "#warthunder" in wt[0].description.lower()


def test_build_short_nle_plan_includes_1416_500_and_content_box(tmp_path: Path) -> None:
    clip = SimpleNamespace(start_sec=10.0, end_sec=50.0, title="Clip")
    shots = [
        SimpleNamespace(
            start_sec=0.0,
            end_sec=20.0,
            crop_x=0.44,
            layout_type="split_facecam",
            cam_box=(1500, 700, 360, 290),
            corner="bottom_right",
            content_box=(200, 80, 840, 896),
        ),
        SimpleNamespace(
            start_sec=20.0,
            end_sec=40.0,
            crop_x=0.5,
            layout_type="screen_fit",
            cam_box=None,
            corner=None,
            content_box=(160, 80, 840, 896),
        ),
    ]
    plan = build_short_nle_plan(tmp_path / "src.mp4", clip, {}, reframe_shots=shots)
    c0, c1 = plan["klipler"]
    assert c0["layout_type"] == "split_facecam"
    assert c0["split_facecam"]["top_height"] == 1416
    assert c0["split_facecam"]["bottom_height"] == 500
    assert c0["split_facecam"]["content_box"] == [200, 80, 840, 896]
    assert c1["layout_type"] == "screen_fit"
    assert c1["content_box"] == [160, 80, 840, 896]
