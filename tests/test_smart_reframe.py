from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np

from core.shorts_ai import SelectedShortClip
from core.shorts_render import _normalize_render_shots, render_short_video
from core.smart_reframe import (
    CornerAnchor,
    FrameFaceObservation,
    ReframeShot,
    analyze_frames_for_hybrid_split,
    analyze_frames_for_reframe,
    build_hybrid_split_timeline,
    compute_content_roi,
    compute_reframe_shots,
    recommended_subtitle_margin_v,
    resolve_corner_anchor,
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


def test_facecam_corner_anchor_hysteresis_holds_across_head_turn() -> None:
    """1. Hysteresis & Corner Anchor lock:
    Even if the streamer turns their head and face detection drops out for >3 seconds
    inside a continuous scene (no hard scene cut), mode stays locked on split_facecam
    with a single jitter-free cam_box instead of collapsing to screen_fit letterbox.
    """
    sample_fps = 3.0
    # 9.0s continuous gameplay scene (27 frames at 3 FPS):
    # - 0.0..2.0s (frames 0..5): live facecam detected in bottom_right (with slight +-2px face wobble)
    # - 2.0..5.33s (frames 6..15, 3.33s dropout): streamer turns head -> 0 faces detected
    # - 5.33..9.0s (frames 16..26): streamer looks back -> live facecam detected again
    frames: list[np.ndarray] = []
    boxes_per_frame: list[list[tuple[int, int, int, int]]] = []
    for i in range(27):
        fr = np.full((270, 480, 3), 75, dtype=np.uint8)
        # Main gameplay motion in upper-left/center region
        fr[40:170, 60:260] = 95 + ((i * 17) % 60)
        # Live webcam activity in bottom-right corner
        fr[190:246, 396:454] = 55 if (i % 2 == 0) else 165
        frames.append(fr)

        if 6 <= i <= 15:
            boxes_per_frame.append([])  # 3.33s head-turn dropout
        else:
            jitter = (i % 3) - 1
            boxes_per_frame.append([(402 + jitter, 194 - jitter, 46, 46)])

    call_idx = {"i": 0}

    def _detector(_fr: np.ndarray) -> list[tuple[int, int, int, int]]:
        idx = call_idx["i"]
        call_idx["i"] += 1
        return boxes_per_frame[idx]

    shots = analyze_frames_for_hybrid_split(
        frames_rgb=frames,
        src_width=1920,
        src_height=1080,
        clip_duration=9.0,
        sample_fps=sample_fps,
        face_detector=_detector,
    )

    assert len(shots) == 1
    assert shots[0].layout_type == "split_facecam"
    assert shots[0].start_sec == 0.0
    assert shots[0].end_sec == 9.0
    assert shots[0].corner == "bottom_right"
    assert shots[0].cam_box is not None

    # Also verify tail hysteresis: face lost for 3.5s right before a hard scene cut at t=6.0s
    obs_tail: list[FrameFaceObservation] = []
    for i in range(24):  # 8.0s at 3 FPS; hard cut to B-roll at frame 18 (t=6.0s)
        is_cut = i == 18
        has_face = i < 8  # face detected 0.0..2.33s, then 3.67s head turn until cut at 6.0s
        obs_tail.append(
            FrameFaceObservation(
                frame_idx=i,
                time_sec=round(i / 3.0, 4),
                is_scene_cut=is_cut,
                corner_boxes={"bottom_right": (0.83, 0.72, 0.10, 0.17)} if has_face else {},
                corner_roi_motion={"bottom_right": 14.0} if has_face else {},
            )
        )
    anchor = resolve_corner_anchor(obs_tail, 1920, 1080, sample_fps=3.0)
    assert anchor is not None and anchor.corner == "bottom_right"
    tail_shots = build_hybrid_split_timeline(
        observations=obs_tail,
        src_width=1920,
        src_height=1080,
        clip_duration=8.0,
        sample_fps=3.0,
        anchor=anchor,
        hysteresis_sec=4.5,
    )
    assert len(tail_shots) == 2
    assert tail_shots[0].layout_type == "split_facecam"
    assert (tail_shots[0].start_sec, tail_shots[0].end_sec) == (0.0, 6.0)
    assert tail_shots[1].layout_type == "screen_fit"
    assert (tail_shots[1].start_sec, tail_shots[1].end_sec) == (6.0, 8.0)


def test_static_face_and_broll_thumbnail_rejected_from_split_facecam() -> None:
    """2. Static Face & B-Roll Thumbnail Filter:
    - A frozen archive photo or YouTube thumbnail face (zero pixel motion, even with 1-2px
      detector bbox wobble) must NEVER trigger split_facecam.
    - After a hard scene cut from a live anchored facecam scene into a static thumbnail scene
      (or non-anchor corner/center B-roll face), split_facecam must NOT activate on the B-roll scene.
    - Conversely, a live streamer pausing motionless for 2.5s inside the SAME uncut scene stays locked.
    """
    sample_fps = 3.0

    # Part A: Clip containing ONLY a static YouTube thumbnail in bottom-right (with 2px detector wobble)
    static_base = np.full((270, 480, 3), 120, dtype=np.uint8)
    # High-contrast static portrait pattern inside corner thumbnail
    static_base[190:245, 398:452, 0] = np.linspace(20, 230, 54, dtype=np.uint8)[np.newaxis, :]
    static_frames = [static_base.copy() for _ in range(15)]
    wobble_idx = {"i": 0}

    def _wobbly_static_detector(_fr: np.ndarray) -> list[tuple[int, int, int, int]]:
        k = wobble_idx["i"]
        wobble_idx["i"] += 1
        dx = 2 if (k % 2 == 0) else 0
        return [(400 + dx, 192, 46, 48)]

    static_shots = analyze_frames_for_hybrid_split(
        frames_rgb=static_frames,
        src_width=1920,
        src_height=1080,
        clip_duration=5.0,
        sample_fps=sample_fps,
        min_facecam_motion=1.2,
        face_detector=_wobbly_static_detector,
    )
    assert len(static_shots) == 1
    assert static_shots[0].layout_type == "screen_fit"

    # Part B: Scene 1 (0..4s) live bottom_right facecam + quiet listening pause (2..4s),
    # Hard cut at 4.0s -> Scene 2 (4..7s) static thumbnail face in bottom_right,
    # Hard cut at 7.0s -> Scene 3 (7..10s) moving B-roll face in top_left + small center face.
    s1_live: list[np.ndarray] = []
    for i in range(12):  # 0..4s
        fr = np.full((270, 480, 3), 45, dtype=np.uint8)
        # Streamer moves during 0..2s (i < 6), then holds completely still listening during 2..4s (i >= 6)
        val = (60 if i % 2 == 0 else 170) if i < 6 else 110
        fr[192:244, 400:450] = val
        s1_live.append(fr)

    s2_static_thumb: list[np.ndarray] = []
    for _ in range(9):  # 4..7s (hard cut: bg=200, static photo in bottom_right)
        fr = np.full((270, 480, 3), 200, dtype=np.uint8)
        fr[192:244, 400:450] = 95  # zero temporal motion
        s2_static_thumb.append(fr)

    s3_other_broll: list[np.ndarray] = []
    for i in range(9):  # 7..10s (hard cut: bg=115, moving small faces in top_left & center)
        fr = np.full((270, 480, 3), 115, dtype=np.uint8)
        fr[25:75, 30:80] = 40 if i % 2 == 0 else 180
        fr[110:150, 220:260] = 50 if i % 2 == 0 else 175
        s3_other_broll.append(fr)

    all_frames = s1_live + s2_static_thumb + s3_other_broll

    def _mixed_detector(fr: np.ndarray) -> list[tuple[int, int, int, int]]:
        bg = int(fr[10, 240, 0])
        if bg == 45:
            return [(400, 192, 48, 48)]  # Scene 1: live streamer in locked bottom_right
        if bg == 200:
            return [(400, 192, 48, 48)]  # Scene 2: static thumbnail in bottom_right
        return [(30, 25, 48, 48), (220, 110, 38, 38)]  # Scene 3: non-anchor top_left + center faces

    mixed_shots = analyze_frames_for_hybrid_split(
        frames_rgb=all_frames,
        src_width=1920,
        src_height=1080,
        clip_duration=10.0,
        sample_fps=sample_fps,
        min_facecam_motion=1.2,
        face_detector=_mixed_detector,
    )
    assert len(mixed_shots) == 2
    # Scene 1 kept locked through quiet listening pause (0.0 -> 4.0s)
    assert mixed_shots[0].layout_type == "split_facecam"
    assert (mixed_shots[0].start_sec, mixed_shots[0].end_sec) == (0.0, 4.0)
    # Scenes 2 & 3 both rejected as B-roll -> merged into clean screen_fit (4.0 -> 10.0s)
    assert mixed_shots[1].layout_type == "screen_fit"
    assert (mixed_shots[1].start_sec, mixed_shots[1].end_sec) == (4.0, 10.0)


def test_two_pass_lookahead_aligns_to_zero_and_scene_cut_first_frame() -> None:
    """3. Two-Pass Scene-Cut-Aligned Look-Ahead:
    Even when face detection wakes up 1.0-1.25s AFTER t=0.0 or AFTER a hard scene cut,
    Pass 2 aligns the mode transition to the exact first frame of that scene (0.0s and 5.0s),
    eliminating 1-2s blur letterbox flashes.
    """
    sample_fps = 4.0
    # Scene 1: 0.0..5.0s (frames 0..19, bg=35) -> face missed for first 1.25s (frames 0..4),
    # then large centered speaker detected on frames 5..19.
    scene1 = [np.full((270, 480, 3), 35, dtype=np.uint8) for _ in range(20)]

    # Hard cut at t=5.0s (frame 20) -> Scene 2: 5.0..10.0s (frames 20..39, bg=175) ->
    # face missed for first 1.0s after cut (frames 20..23), then live bottom_left facecam on 24..39.
    scene2: list[np.ndarray] = []
    for i in range(20):
        fr = np.full((270, 480, 3), 175, dtype=np.uint8)
        fr[190:245, 24:78] = 45 if (i % 2 == 0) else 155
        scene2.append(fr)

    frames = scene1 + scene2
    f_idx = {"i": 0}

    def _delayed_detector(_fr: np.ndarray) -> list[tuple[int, int, int, int]]:
        idx = f_idx["i"]
        f_idx["i"] += 1
        if idx < 5:
            return []  # 1.25s initial wakeup delay at 00:00
        if idx < 20:
            return [(190, 65, 95, 100)]  # studio_full speaker
        if idx < 24:
            return []  # 1.00s wakeup delay right after t=5.0s hard cut
        return [(26, 192, 48, 48)]  # bottom_left live facecam

    shots = analyze_frames_for_hybrid_split(
        frames_rgb=frames,
        src_width=1920,
        src_height=1080,
        clip_duration=10.0,
        sample_fps=sample_fps,
        face_detector=_delayed_detector,
    )

    assert len(shots) == 2
    assert shots[0].layout_type == "studio_full"
    assert shots[0].start_sec == 0.0
    assert shots[0].end_sec == 5.0
    assert shots[1].layout_type == "split_facecam"
    assert shots[1].start_sec == 5.0
    assert shots[1].end_sec == 10.0
    assert shots[1].corner == "bottom_left"
    assert all(s.layout_type != "screen_fit" for s in shots)


def test_flicker_suppression_render_timeline_and_center_podcast_compat(tmp_path: Path) -> None:
    """4. Flicker Suppression, Frame-Accurate Render Trim Timeline & Center/Podcast Compatibility."""
    # Part A: Suppress < 1.35s intra-scene mode flicker & < 1.2s flashbang screen_fit sandwich
    anchor = CornerAnchor(
        corner="bottom_right",
        face_box_norm=(0.82, 0.72, 0.10, 0.18),
        cam_box=(1480, 700, 360, 288),
        main_crop_x=0.44,
        confirmed_duration_sec=9.0,
    )
    obs: list[FrameFaceObservation] = []
    for i in range(30):  # 10.0s at 3 FPS
        # Frames 9..10 (0.67s) have a spurious large-box blip; frames 20..21 (0.67s) have a flashbang cut sandwich
        is_cut = i in (20, 22)
        if i in (9, 10):
            obs.append(
                FrameFaceObservation(
                    frame_idx=i,
                    time_sec=round(i / 3.0, 4),
                    studio_face=(0.50, 0.45, 0.30),
                )
            )
        elif i in (20, 21):
            obs.append(
                FrameFaceObservation(
                    frame_idx=i,
                    time_sec=round(i / 3.0, 4),
                    is_scene_cut=is_cut,
                )
            )
        else:
            obs.append(
                FrameFaceObservation(
                    frame_idx=i,
                    time_sec=round(i / 3.0, 4),
                    is_scene_cut=is_cut,
                    corner_boxes={"bottom_right": (0.82, 0.72, 0.10, 0.18)},
                    corner_roi_motion={"bottom_right": 12.0},
                )
            )

    clean_shots = build_hybrid_split_timeline(
        observations=obs,
        src_width=1920,
        src_height=1080,
        clip_duration=10.0,
        sample_fps=3.0,
        anchor=anchor,
    )
    assert len(clean_shots) == 1
    assert clean_shots[0].layout_type == "split_facecam"
    assert (clean_shots[0].start_sec, clean_shots[0].end_sec) == (0.0, 10.0)

    # Part B: Frame-accurate multi-shot FFmpeg trim normalization (no gap, no overlap, open-ended last shot)
    multi_shots = [
        ReframeShot(0.0, 5.0, 0.5, "studio_full"),
        ReframeShot(5.0, 10.0, 0.44, "split_facecam", cam_box=(1480, 700, 360, 288), content_box=(200, 76, 776, 896)),
    ]
    norm = _normalize_render_shots(multi_shots, duration_sec=10.5)
    assert len(norm) == 2
    assert (norm[0][0], norm[0][1]) == (0.0, 5.0)
    assert (norm[1][0], norm[1][1]) == (5.0, 10.5)

    captured: dict[str, list[str]] = {}

    def _fake_ffmpeg(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        captured["cmd"] = list(cmd)
        (work_dir / "out_final.mp4").write_bytes(b"mp4")

    src_vid = tmp_path / "src.mp4"
    src_vid.write_bytes(b"v")
    clip = SelectedShortClip("00:00:00", "00:00:10", 0.0, 10.0, "T", "D", "R")
    with (
        mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_fake_ffmpeg),
    ):
        render_short_video(
            source_video=src_vid,
            clip=clip,
            ass_subtitle_path=tmp_path / "none.ass",
            output_mp4_path=tmp_path / "out.mp4",
            burn_subtitles=False,
            audio_stream_indices=[0],
            reframe_shots=multi_shots,
        )
    fc = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
    assert "[vsrc0]trim=start=0.000:end=5.000,setpts=PTS-STARTPTS[vt0]" in fc
    assert "[vsrc1]trim=start=5.000,setpts=PTS-STARTPTS[vt1]" in fc

    # Part C: Center mode returns static 0.5 crop without decoding frames
    center_shots = compute_reframe_shots(
        video_path=src_vid,
        start_sec=0.0,
        end_sec=8.0,
        src_width=1920,
        src_height=1080,
        framing_mode="center",
    )
    assert len(center_shots) == 1
    assert center_shots[0].layout_type == "studio_full"
    assert center_shots[0].crop_x == 0.5 and center_shots[0].end_sec == 8.0
