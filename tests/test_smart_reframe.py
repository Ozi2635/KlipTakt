from __future__ import annotations

import numpy as np

from core.smart_reframe import (
    ReframeShot,
    analyze_frames_for_hybrid_split,
    analyze_frames_for_reframe,
    compute_content_roi,
    recommended_subtitle_margin_v,
)


def test_recommended_subtitle_margin_v() -> None:
    assert recommended_subtitle_margin_v(None, 520) == 520
    assert recommended_subtitle_margin_v([ReframeShot(0.0, 5.0, 0.5, "split_facecam")], 520) == 555
    assert recommended_subtitle_margin_v([ReframeShot(0.0, 5.0, 0.5, "screen_fit")], 520) == 555
    assert (
        recommended_subtitle_margin_v(
            [
                ReframeShot(0.0, 5.0, 0.5, "split_facecam"),
                ReframeShot(5.0, 10.0, 0.5, "screen_fit"),
            ],
            520,
        )
        == 555
    )
    assert recommended_subtitle_margin_v([ReframeShot(0.0, 5.0, 0.5, "studio_full", face_low=True)], 520) == 760


def test_compute_content_roi_even_and_safe_band() -> None:
    frames = []
    for i in range(6):
        fr = np.zeros((270, 480, 3), dtype=np.uint8)
        # Put high-activity texture on the left half away from bottom-right cam_box
        fr[40:220, 80:220] = (i * 40) % 255
        frames.append(fr)
    x, y, w, h = compute_content_roi(frames, 1920, 1080, cam_box=(1500, 720, 360, 290))
    assert x % 2 == 0 and y % 2 == 0 and w % 2 == 0 and h % 2 == 0
    assert y >= int(1080 * 0.07)
    assert y + h <= int(1080 * 0.90) + 2
    assert x + w <= 1920


def test_analyze_frames_for_reframe_scene_cut_resets_immediately() -> None:
    f1 = np.full((270, 480, 3), 20, dtype=np.uint8)
    f2 = np.full((270, 480, 3), 220, dtype=np.uint8)
    frames = [f1, f1, f2, f2, f2, f2]

    def _detector(frame: np.ndarray):
        if int(frame[0, 0, 0]) < 100:
            return [(60, 80, 80, 90)]   # speaker left
        return [(340, 80, 80, 90)]      # hard cut -> speaker right

    shots = analyze_frames_for_reframe(
        frames_rgb=frames,
        src_width=1920,
        src_height=1080,
        clip_duration=1.5,
        sample_fps=4.0,
        min_hold_sec=2.2,
        face_detector=_detector,
    )
    assert len(shots) >= 2
    assert shots[0].crop_x < 0.45
    assert shots[-1].crop_x > 0.55


def test_analyze_frames_for_hybrid_split_classifies_three_modes() -> None:
    # Scene 1: large centered studio speaker
    s1 = [np.full((270, 480, 3), 30, dtype=np.uint8) for _ in range(4)]
    # Scene 2: live corner facecam (alternating brightness inside corner face box)
    s2 = []
    for i in range(6):
        fr = np.full((270, 480, 3), 180, dtype=np.uint8)
        fr[190:240, 400:450] = 40 if i % 2 == 0 else 160
        s2.append(fr)
    # Scene 3: faceless screen B-roll
    s3 = [np.full((270, 480, 3), 90, dtype=np.uint8) for _ in range(4)]
    frames = s1 + s2 + s3

    def _detector(frame: np.ndarray):
        bg = int(frame[0, 0, 0])
        if bg == 30:
            return [(190, 70, 90, 95)]   # large centered face (h_ratio ~0.35)
        if bg == 180:
            return [(400, 190, 48, 48)]  # small live corner face (bottom_right)
        return []

    shots = analyze_frames_for_hybrid_split(
        frames_rgb=frames,
        src_width=1920,
        src_height=1080,
        clip_duration=len(frames) / 3.0,
        sample_fps=3.0,
        min_facecam_motion=1.0,
        face_detector=_detector,
    )
    layouts = [s.layout_type for s in shots]
    assert "studio_full" in layouts
    assert "split_facecam" in layouts
    assert "screen_fit" in layouts
    split_shot = next(s for s in shots if s.layout_type == "split_facecam")
    assert split_shot.cam_box is not None and split_shot.content_box is not None
    screen_shot = next(s for s in shots if s.layout_type == "screen_fit")
    assert screen_shot.content_box == (0, 0, 1920, 1080)


def test_podcast_single_speaker_sway_avoids_unnecessary_jumpcuts() -> None:
    # 20 frames (5.0s at 4 FPS), single speaker gently swaying by +-22px (~0.046 * fw > 0.04 old deadzone,
    # yet safely inside 0.22 * crop_w_norm (~0.0696) and inside the 0.12 edge margin).
    frames = [np.full((270, 480, 3), 50, dtype=np.uint8) for _ in range(20)]
    xs = [205 if (i // 5) % 2 == 0 else 227 for i in range(20)]
    idx_box = {"i": 0}

    def _detector(_frame: np.ndarray):
        x = xs[idx_box["i"]]
        idx_box["i"] += 1
        return [(x, 70, 50, 85)]

    shots = analyze_frames_for_reframe(
        frames_rgb=frames,
        src_width=1920,
        src_height=1080,
        clip_duration=5.0,
        sample_fps=4.0,
        min_hold_sec=2.2,
        deadzone=0.04,
        face_detector=_detector,
    )
    assert len(shots) == 1


def test_podcast_single_speaker_rejects_short_outlier_and_protects_face_edge() -> None:
    # Part 1: 0.25s (2 frames) far-right outlier both replacing and co-occurring with primary speaker
    frames = [np.full((270, 480, 3), 60, dtype=np.uint8) for _ in range(20)]
    idx_box = {"i": 0}

    def _detector(_frame: np.ndarray):
        i = idx_box["i"]
        idx_box["i"] += 1
        if i == 10:
            return [(395, 80, 50, 80)]  # short spurious outlier alone (|dx| > 0.20 * fw)
        if i == 11:
            return [(190, 70, 80, 90), (395, 80, 50, 80)]  # co-occurring outlier
        return [(190, 70, 80, 90)]

    shots = analyze_frames_for_reframe(
        frames_rgb=frames,
        src_width=1920,
        src_height=1080,
        clip_duration=5.0,
        sample_fps=4.0,
        min_hold_sec=2.2,
        face_detector=_detector,
    )
    assert len(shots) == 1
    cx = shots[0].crop_x
    crop_w_norm = (1080.0 * (9.0 / 16.0)) / 1920.0
    half_crop = crop_w_norm / 2.0
    margin = 0.12 * crop_w_norm
    assert abs(cx - (230.0 / 480.0)) < 0.05
    assert (190.0 / 480.0) >= (cx - half_crop + margin) - 1e-3
    assert (270.0 / 480.0) <= (cx + half_crop - margin) + 1e-3

    # Part 2: Speaker actually leans far enough to breach crop edge -> crop updates safely
    lean_frames = [np.full((270, 480, 3), 60, dtype=np.uint8) for _ in range(16)]
    lean_idx = {"i": 0}

    def _lean_detector(_frame: np.ndarray):
        i = lean_idx["i"]
        lean_idx["i"] += 1
        x = 190 if i < 6 else 255  # shifts face_right to 335/480 = 0.698, breaching safety margin
        return [(x, 70, 80, 90)]

    lean_shots = analyze_frames_for_reframe(
        frames_rgb=lean_frames,
        src_width=1920,
        src_height=1080,
        clip_duration=4.0,
        sample_fps=4.0,
        min_hold_sec=2.2,
        face_detector=_lean_detector,
    )
    assert len(lean_shots) >= 2
    end_cx = lean_shots[-1].crop_x
    assert (335.0 / 480.0) <= (end_cx + half_crop - margin) + 1e-3
