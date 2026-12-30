"""FFmpeg 16:9 -> 9:16 (1080x1920) vertical renderer with:
- Pure-ASCII temporary workspace (emoji & special-character safe on Windows)
- Pipe-deadlock-safe stderr logging & timeout handling
- Optional Smart Reframe multi-shot hard-cut crop pipeline
- Multi-track Game + Mic stereo mixing (amix + alimiter)
- HUD-friendly .ass subtitle burning and companion .txt metadata writer
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.cancellation import (
    OperationCancelled,
    check_cancelled,
    get_active_controller,
    wait_proc_cancellable,
)
from core.logging_utils import append_diag_log
from core.shorts_ai import SelectedShortClip

END_BREATHING_PAD_SEC = 0.0
SHORTS_LOUDNORM_FILTER: str = "loudnorm=I=-14:TP=-1.0:LRA=11"

GPU_ENCODER_CANDIDATES: tuple[str, ...] = ("h264_nvenc", "h264_amf", "h264_qsv")
CPU_ENCODER: str = "libx264"
VALID_VIDEO_ENCODER_MODES: tuple[str, ...] = ("auto", "cpu")

_probed_auto_encoder: str | None = None


def reset_video_encoder_cache() -> None:
    """Clear the cached auto-detected hardware video encoder (for tests or re-probing)."""
    global _probed_auto_encoder
    _probed_auto_encoder = None


def _probe_single_encoder(
    ffmpeg_bin: str,
    encoder_name: str,
    timeout_sec: float = 3.5,
) -> bool:
    """Run a 1-frame 256x256 synthetic lavfi null encode to verify real hardware availability."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1:r=30",
        "-frames:v",
        "1",
        "-c:v",
        encoder_name,
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
            creationflags=SUBPROCESS_FLAGS,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def resolve_shorts_video_encoder(
    video_encoder: str = "auto",
    ffmpeg_bin: str | None = None,
) -> str:
    """Resolve active H.264 encoder for Shorts rendering ('auto' probes GPU once per session, 'cpu' forces libx264)."""
    global _probed_auto_encoder

    mode = str(video_encoder or "auto").strip().lower()
    if mode == "cpu":
        append_diag_log(f"Shorts video kodlayıcı: {CPU_ENCODER} (CPU)")
        return CPU_ENCODER

    if _probed_auto_encoder is not None:
        return _probed_auto_encoder

    ff_bin = ffmpeg_bin
    if not ff_bin:
        try:
            ff_bin, _ = ensure_ffmpeg_in_path()
        except Exception:
            ff_bin = ""

    chosen = CPU_ENCODER
    if ff_bin:
        for candidate in GPU_ENCODER_CANDIDATES:
            if _probe_single_encoder(ff_bin, candidate):
                chosen = candidate
                break

    _probed_auto_encoder = chosen
    hw_tag = "CPU" if chosen == CPU_ENCODER else "GPU"
    append_diag_log(f"Shorts video kodlayıcı: {chosen} ({hw_tag})")
    return chosen


def build_video_encoder_args(encoder_name: str) -> list[str]:
    """Build encoder-specific FFmpeg video codec flags (never leaks -crf into GPU encoders)."""
    enc = str(encoder_name or CPU_ENCODER).strip().lower()
    if enc == "h264_nvenc":
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "20",
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
        ]
    if enc == "h264_amf":
        return [
            "-c:v",
            "h264_amf",
            "-quality",
            "balanced",
            "-rc",
            "cqp",
            "-qp_i",
            "20",
            "-qp_p",
            "20",
            "-pix_fmt",
            "yuv420p",
        ]
    if enc == "h264_qsv":
        return [
            "-c:v",
            "h264_qsv",
            "-preset",
            "medium",
            "-global_quality",
            "20",
            "-pix_fmt",
            "yuv420p",
        ]
    return [
        "-c:v",
        CPU_ENCODER,
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
    ]


def _run_ffmpeg_safe(
    cmd: list[str],
    work_dir: Path,
    label: str,
    cwd: Path | None = None,
    timeout_sec: int = 1800,
) -> None:
    """Run FFmpeg with stdout=DEVNULL and stderr redirected to an ASCII log file
    so OS pipe buffers can never fill up and deadlock on Windows.
    """
    err_log = work_dir / "ffmpeg_err.log"
    ctrl = get_active_controller()
    check_cancelled("shorts_render", ctrl)
    with open(err_log, "wb") as ef:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.DEVNULL,
            stderr=ef,
            creationflags=SUBPROCESS_FLAGS,
        )
        if ctrl is not None:
            ctrl.register_proc(proc)
        try:
            ret = wait_proc_cancellable(
                proc,
                timeout_sec=timeout_sec,
                stage="shorts_render",
                controller=ctrl,
            )
        except OperationCancelled:
            raise
        except subprocess.TimeoutExpired as exc:
            tail = _read_err_tail(err_log)
            raise RuntimeError(
                f"FFmpeg timed out after {timeout_sec}s ({label}):\n{tail}"
            ) from exc
        finally:
            if ctrl is not None:
                ctrl.unregister_proc(proc)

    if ret != 0:
        tail = _read_err_tail(err_log)
        raise RuntimeError(f"FFmpeg failed (exit {ret}, {label}):\n{tail}")


def _read_err_tail(log_path: Path, lines: int = 25) -> str:
    if not log_path.is_file():
        return "(no stderr log)"
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        return "\n".join(text.splitlines()[-lines:])
    except OSError:
        return "(could not read stderr log)"


def _crop_x_expr(crop_x: float) -> str:
    cx = min(1.0, max(0.0, float(crop_x)))
    if abs(cx - 0.5) <= 0.005:
        return "(iw-1080)/2"
    return f"max(0\\,min(iw-1080\\,round(iw*{cx:.4f}-540)))"


def _normalize_render_shots(
    reframe_shots: list[Any] | None,
    duration_sec: float,
) -> list[tuple[float, float, Any]]:
    """Build a gapless, overlap-free [(start_sec, end_sec, shot), ...] timeline over [0.0, duration_sec]
    so multi-shot FFmpeg trim/concat never drops or duplicates frames across transitions.
    """
    raw = [
        s
        for s in (reframe_shots or [])
        if float(s.end_sec) > float(s.start_sec) and float(s.start_sec) < duration_sec
    ]
    if not raw:
        return []

    timeline: list[tuple[float, float, Any]] = []
    cursor = 0.0
    min_shot_dur = 0.05  # >= ~1.5 frames at 30fps

    for idx, shot in enumerate(raw):
        s_t = 0.0 if not timeline else cursor
        is_last = idx == len(raw) - 1
        e_t = duration_sec if is_last else min(duration_sec, round(float(shot.end_sec), 3))
        if e_t - s_t < min_shot_dur:
            if is_last and timeline:
                ps, _, pshot = timeline[-1]
                timeline[-1] = (ps, duration_sec, pshot)
            continue
        timeline.append((round(s_t, 3), round(e_t, 3), shot))
        cursor = round(e_t, 3)
        if cursor >= duration_sec - min_shot_dur and not is_last:
            ps, _, pshot = timeline[-1]
            timeline[-1] = (ps, duration_sec, pshot)
            break

    if timeline and timeline[-1][1] < duration_sec:
        ps, _, pshot = timeline[-1]
        timeline[-1] = (ps, duration_sec, pshot)
    return timeline


def _resolve_audio_streams(
    audio_stream_indices: list[int] | None,
    secondary_speech_track: int | None = None,
) -> list[int]:
    """Deduplicate 0-based audio stream indices and safely append optional secondary speech track."""
    streams = list(
        dict.fromkeys(int(i) for i in (audio_stream_indices or []) if int(i) >= 0)
    )
    if secondary_speech_track is not None:
        sec_idx = int(secondary_speech_track)
        if sec_idx >= 0 and sec_idx not in streams:
            streams.append(sec_idx)
    return streams


def render_short_video(
    source_video: Path,
    clip: SelectedShortClip,
    ass_subtitle_path: Path,
    output_mp4_path: Path,
    burn_subtitles: bool = True,
    audio_stream_indices: list[int] | None = None,
    secondary_speech_track: int | None = None,
    reframe_shots: list[Any] | None = None,
    facecam_layout: Any | None = None,
    video_encoder: str = "auto",
) -> Path:
    """Cut clip (+0.5s end pad, max 59.8s), reframe 16:9 -> 9:16 (1080x1920),
    mix selected audio streams (including optional 0-based secondary speech track) into a single
    stereo track, and burn .ass subtitles.
    All intermediate files live inside a pure-ASCII temp directory to prevent
    Windows emoji/special-character FFmpeg crashes.
    """
    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    active_encoder = resolve_shorts_video_encoder(video_encoder, ffmpeg_bin=ffmpeg_bin)
    output_mp4_path = output_mp4_path.resolve()
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    raw_duration = (clip.end_sec - clip.start_sec) + END_BREATHING_PAD_SEC
    duration_sec = min(59.8, round(max(1.0, raw_duration), 3))

    unique_streams = _resolve_audio_streams(audio_stream_indices, secondary_speech_track)
    shot_timeline = _normalize_render_shots(reframe_shots, duration_sec)

    def _build_shot_filter_chain(src_label: str, idx: int, shot: Any, out_label: str) -> list[str]:
        layout = getattr(shot, "layout_type", "studio_full")
        cx = float(getattr(shot, "crop_x", 0.5))
        cx_expr = _crop_x_expr(cx)
        cam_box = getattr(shot, "cam_box", None)
        content_box = getattr(shot, "content_box", None)
        if content_box is not None:
            rx, ry, rw, rh = (int(v) for v in content_box)
            content_crop = f"crop={rw}:{rh}:{rx}:{ry},"
        else:
            content_crop = ""

        if layout == "split_facecam" and cam_box is not None:
            cbx, cby, cbw, cbh = (int(v) for v in cam_box)
            return [
                f"[{src_label}]split=2[sfg{idx}][scm{idx}]",
                f"[sfg{idx}]{content_crop}scale=1080:1416:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop=1080:1416:(iw-1080)/2:(ih-1416)/2,"
                f"pad=1080:1420:0:0:color=0x0F172A,setsar=1[top{idx}]",
                f"[scm{idx}]crop={cbw}:{cbh}:{cbx}:{cby},split=2[scmb{idx}][scmf{idx}]",
                f"[scmb{idx}]scale=1080:500:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop=1080:500:(iw-1080)/2:(ih-500)/2,gblur=sigma=24,"
                f"eq=brightness=-0.28:saturation=0.7[bbg{idx}]",
                f"[scmf{idx}]scale=1080:500:force_original_aspect_ratio=decrease:flags=lanczos[bfg{idx}]",
                f"[bbg{idx}][bfg{idx}]overlay=(W-w)/2:(H-h)/2,setsar=1[bot{idx}]",
                f"[top{idx}][bot{idx}]vstack=inputs=2[{out_label}]",
            ]
        if layout == "screen_fit":
            return [
                f"[{src_label}]split=2[sbg{idx}][sfg{idx}]",
                f"[sbg{idx}]crop=iw*0.70:ih*0.70:iw*0.15:ih*0.15,"
                f"scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop=1080:1920:(iw-1080)/2:(ih-1920)/2,gblur=sigma=36,"
                f"eq=brightness=-0.38:saturation=0.45[fbg{idx}]",
                f"[sfg{idx}]scale=1080:608:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,"
                f"pad=iw:ih+4:0:2:color=0x111111[ffg{idx}]",
                f"[fbg{idx}][ffg{idx}]overlay=(W-w)/2:480,setsar=1[{out_label}]",
            ]
        return [
            f"[{src_label}]scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop=1080:1920:{cx_expr}:(ih-1920)/2,setsar=1[{out_label}]",
        ]

    # Backward-compatible facecam_layout -> single split_facecam shot
    if not shot_timeline and facecam_layout is not None:
        from types import SimpleNamespace

        shot_timeline = [
            (
                0.0,
                duration_sec,
                SimpleNamespace(
                    start_sec=0.0,
                    end_sec=duration_sec,
                    crop_x=float(facecam_layout.main_crop_x),
                    layout_type="split_facecam",
                    cam_box=tuple(facecam_layout.cam_box),
                ),
            )
        ]

    ctrl = get_active_controller()
    check_cancelled("shorts_render", ctrl)
    work_dir = Path(tempfile.mkdtemp(prefix="kliptakt_"))
    if ctrl is not None:
        ctrl.register_temp_dir(str(work_dir))
        ctrl.register_in_progress_file(str(output_mp4_path))
    try:
        temp_out = work_dir / "out_final.mp4"
        use_ass = False
        if burn_subtitles and ass_subtitle_path.is_file():
            shutil.copy2(ass_subtitle_path, work_dir / "sub_01.ass")
            use_ass = True

        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{clip.start_sec:.3f}",
            "-i",
            str(source_video.resolve()),
            "-t",
            f"{duration_sec:.3f}",
        ]

        has_special_layout = any(
            getattr(s, "layout_type", "studio_full") in ("split_facecam", "screen_fit")
            for _, _, s in shot_timeline
        )

        if len(shot_timeline) >= 2 or has_special_layout:
            if len(shot_timeline) == 1:
                fc_parts = _build_shot_filter_chain("0:v:0", 0, shot_timeline[0][2], "vcat")
            else:
                split_labels = "".join(f"[vsrc{i}]" for i in range(len(shot_timeline)))
                fc_parts = [f"[0:v:0]split={len(shot_timeline)}{split_labels}"]
                for i, (s_t, e_t, shot) in enumerate(shot_timeline):
                    if i == len(shot_timeline) - 1:
                        # Open-ended final trim preserves every decoded frame right up to -t duration_sec
                        fc_parts.append(f"[vsrc{i}]trim=start={s_t:.3f},setpts=PTS-STARTPTS[vt{i}]")
                    else:
                        fc_parts.append(
                            f"[vsrc{i}]trim=start={s_t:.3f}:end={e_t:.3f},setpts=PTS-STARTPTS[vt{i}]"
                        )
                    fc_parts.extend(_build_shot_filter_chain(f"vt{i}", i, shot, f"vs{i}"))
                cat_in = "".join(f"[vs{i}]" for i in range(len(shot_timeline)))
                fc_parts.append(f"{cat_in}concat=n={len(shot_timeline)}:v=1:a=0[vcat]")

            if use_ass:
                fc_parts.append("[vcat]ass=sub_01.ass[vout]")
            else:
                fc_parts.append("[vcat]null[vout]")

            if len(unique_streams) >= 2:
                a_inputs = "".join(f"[0:a:{i}]" for i in unique_streams)
                fc_parts.append(
                    f"{a_inputs}amix=inputs={len(unique_streams)}:duration=longest:"
                    f"dropout_transition=0:normalize=0,alimiter=limit=0.95,{SHORTS_LOUDNORM_FILTER}[aout]"
                )
                cmd.extend(
                    [
                        "-filter_complex",
                        ";".join(fc_parts),
                        "-map",
                        "[vout]",
                        "-map",
                        "[aout]",
                    ]
                )
            elif len(unique_streams) == 1:
                cmd.extend(
                    [
                        "-filter_complex",
                        ";".join(fc_parts),
                        "-af",
                        SHORTS_LOUDNORM_FILTER,
                        "-map",
                        "[vout]",
                        "-map",
                        f"0:a:{unique_streams[0]}?",
                    ]
                )
            else:
                cmd.extend(
                    [
                        "-filter_complex",
                        ";".join(fc_parts),
                        "-af",
                        SHORTS_LOUDNORM_FILTER,
                        "-map",
                        "[vout]",
                        "-map",
                        "0:a?",
                    ]
                )
        else:
            cx_expr = (
                _crop_x_expr(float(shot_timeline[0][2].crop_x))
                if len(shot_timeline) == 1
                else "(iw-1080)/2"
            )
            filters = [
                "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos",
                f"crop=1080:1920:{cx_expr}:(ih-1920)/2",
                "setsar=1",
            ]
            if use_ass:
                filters.append("ass=sub_01.ass")
            vf_expr = ",".join(filters)

            if len(unique_streams) >= 2:
                v_chain = f"[0:v:0]{vf_expr}[vout]"
                a_inputs = "".join(f"[0:a:{i}]" for i in unique_streams)
                a_chain = (
                    f"{a_inputs}amix=inputs={len(unique_streams)}:duration=longest:"
                    f"dropout_transition=0:normalize=0,alimiter=limit=0.95,{SHORTS_LOUDNORM_FILTER}[aout]"
                )
                cmd.extend(
                    [
                        "-filter_complex",
                        f"{v_chain};{a_chain}",
                        "-map",
                        "[vout]",
                        "-map",
                        "[aout]",
                    ]
                )
            elif len(unique_streams) == 1:
                cmd.extend(
                    [
                        "-vf",
                        vf_expr,
                        "-af",
                        SHORTS_LOUDNORM_FILTER,
                        "-map",
                        "0:v:0",
                        "-map",
                        f"0:a:{unique_streams[0]}?",
                    ]
                )
            else:
                cmd.extend(["-vf", vf_expr, "-af", SHORTS_LOUDNORM_FILTER])

        audio_and_tail = [
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-avoid_negative_ts",
            "make_zero",
            str(temp_out),
        ]
        full_cmd = [*cmd, *build_video_encoder_args(active_encoder), *audio_and_tail]

        try:
            _run_ffmpeg_safe(
                full_cmd,
                work_dir=work_dir,
                label=output_mp4_path.name,
                cwd=work_dir if use_ass else None,
            )
        except OperationCancelled:
            raise
        except Exception as gpu_err:
            if active_encoder == CPU_ENCODER or (ctrl is not None and ctrl.is_cancelled):
                check_cancelled("shorts_render", ctrl)
                raise
            check_cancelled("shorts_render", ctrl)
            err_head = str(gpu_err).splitlines()[0][:160]
            append_diag_log(
                f"shorts_encoder_fallback from={active_encoder} to={CPU_ENCODER} "
                f"clip={output_mp4_path.name} err={err_head}"
            )
            try:
                if temp_out.exists():
                    temp_out.unlink()
            except OSError:
                pass
            cpu_cmd = [*cmd, *build_video_encoder_args(CPU_ENCODER), *audio_and_tail]
            _run_ffmpeg_safe(
                cpu_cmd,
                work_dir=work_dir,
                label=f"{output_mp4_path.name} [CPU fallback]",
                cwd=work_dir if use_ass else None,
            )
        check_cancelled("shorts_render", ctrl)
        if not temp_out.is_file():
            raise RuntimeError(f"FFmpeg did not produce output MP4 ({output_mp4_path.name})")
        shutil.move(str(temp_out), str(output_mp4_path))
        if ctrl is not None:
            ctrl.unregister_in_progress_file(str(output_mp4_path))
        return output_mp4_path
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if ctrl is not None and not work_dir.exists():
            ctrl.unregister_temp_dir(str(work_dir))


def save_short_metadata_txt(
    clip: SelectedShortClip,
    txt_path: Path,
    labels: dict[str, str] | None = None,
) -> Path:
    """Save companion .txt file containing title, description, selection reason, and source timestamps."""
    lb = labels or {}
    t_title = lb.get("txt_title", "Title")
    t_desc = lb.get("txt_description", "Description")
    t_reason = lb.get("txt_reason", "Why Selected")
    t_range = lb.get("txt_source_range", "Source Range")

    content = (
        f"{t_title}:\n{clip.title}\n\n"
        f"{t_desc}:\n{clip.description}\n\n"
        f"{t_reason}:\n{clip.reason}\n\n"
        f"{t_range}: {clip.start_str} - {clip.end_str} ({clip.duration_sec:.1f}s)\n"
    )
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(content, encoding="utf-8")
    return txt_path


def render_montage_video(
    source_video: Path,
    hits: list[Any],
    output_mp4_path: Path,
    audio_stream_indices: list[int] | None = None,
    secondary_speech_track: int | None = None,
    tmp_dir: Path | None = None,
    video_encoder: str = "auto",
) -> Path:
    """Render each montage micro-hit to 1080x1920 (mixed Game+Mic[+Discord] stereo, no music,
    25-30ms afade) inside a pure-ASCII temp workspace and concatenate losslessly.
    """
    if not hits:
        raise ValueError("At least one montage hit is required.")

    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    active_encoder = resolve_shorts_video_encoder(video_encoder, ffmpeg_bin=ffmpeg_bin)
    output_mp4_path = output_mp4_path.resolve()
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    vf_expr = (
        "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,"
        "crop=1080:1920:(iw-1080)/2:(ih-1920)/2,"
        "setsar=1"
    )
    unique_streams = _resolve_audio_streams(audio_stream_indices, secondary_speech_track)

    ctrl = get_active_controller()
    check_cancelled("shorts_render", ctrl)
    work_dir = Path(tempfile.mkdtemp(prefix="kliptakt_"))
    if ctrl is not None:
        ctrl.register_temp_dir(str(work_dir))
        ctrl.register_in_progress_file(str(output_mp4_path))
    try:
        def _encode_all_segments(enc_name: str) -> list[Path]:
            paths: list[Path] = []
            for idx, hit in enumerate(hits, start=1):
                check_cancelled("shorts_render", ctrl)
                s_sec = max(0.0, float(hit.start_sec))
                e_sec = float(hit.end_sec)
                dur_sec = max(0.5, round(e_sec - s_sec, 3))
                seg_path = work_dir / f"seg_{idx:02d}.mp4"

                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-ss",
                    f"{s_sec:.3f}",
                    "-i",
                    str(source_video.resolve()),
                    "-t",
                    f"{dur_sec:.3f}",
                ]
                fade_out_st = max(0.0, round(dur_sec - 0.030, 3))
                afade_expr = (
                    f"afade=t=in:st=0:d=0.025,afade=t=out:st={fade_out_st:.3f}:d=0.030"
                )
                if len(unique_streams) >= 2:
                    v_chain = f"[0:v:0]{vf_expr}[vout]"
                    a_inputs = "".join(f"[0:a:{i}]" for i in unique_streams)
                    a_chain = (
                        f"{a_inputs}amix=inputs={len(unique_streams)}:duration=longest:"
                        f"dropout_transition=0:normalize=0,alimiter=limit=0.95,"
                        f"{SHORTS_LOUDNORM_FILTER},{afade_expr}[aout]"
                    )
                    cmd.extend(
                        [
                            "-filter_complex",
                            f"{v_chain};{a_chain}",
                            "-map",
                            "[vout]",
                            "-map",
                            "[aout]",
                        ]
                    )
                elif len(unique_streams) == 1:
                    cmd.extend(
                        [
                            "-vf",
                            vf_expr,
                            "-af",
                            f"{SHORTS_LOUDNORM_FILTER},{afade_expr}",
                            "-map",
                            "0:v:0",
                            "-map",
                            f"0:a:{unique_streams[0]}?",
                        ]
                    )
                else:
                    cmd.extend(["-vf", vf_expr, "-af", f"{SHORTS_LOUDNORM_FILTER},{afade_expr}"])

                cmd.extend(build_video_encoder_args(enc_name))
                cmd.extend(
                    [
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-ar",
                        "48000",
                        "-ac",
                        "2",
                        "-avoid_negative_ts",
                        "make_zero",
                        str(seg_path),
                    ]
                )
                _run_ffmpeg_safe(cmd, work_dir=work_dir, label=f"seg_{idx:02d}.mp4")
                if not seg_path.is_file():
                    raise RuntimeError(f"FFmpeg montage segment missing: seg_{idx:02d}.mp4")
                paths.append(seg_path)
            return paths

        try:
            seg_paths = _encode_all_segments(active_encoder)
        except OperationCancelled:
            raise
        except Exception as gpu_err:
            if active_encoder == CPU_ENCODER or (ctrl is not None and ctrl.is_cancelled):
                check_cancelled("shorts_render", ctrl)
                raise
            check_cancelled("shorts_render", ctrl)
            err_head = str(gpu_err).splitlines()[0][:160]
            append_diag_log(
                f"shorts_encoder_fallback from={active_encoder} to={CPU_ENCODER} "
                f"clip={output_mp4_path.name} err={err_head}"
            )
            for old_seg in work_dir.glob("seg_*.mp4"):
                try:
                    old_seg.unlink()
                except OSError:
                    pass
            seg_paths = _encode_all_segments(CPU_ENCODER)

        concat_list = work_dir / "concat.txt"
        lines = [f"file '{p.name}'" for p in seg_paths]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        temp_out = work_dir / "out_final.mp4"
        cat_cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list.name,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(temp_out),
        ]
        _run_ffmpeg_safe(cat_cmd, work_dir=work_dir, label="montage_concat", cwd=work_dir)
        check_cancelled("shorts_render", ctrl)
        if not temp_out.is_file():
            raise RuntimeError(f"FFmpeg montage concat failed ({output_mp4_path.name})")
        shutil.move(str(temp_out), str(output_mp4_path))
        if ctrl is not None:
            ctrl.unregister_in_progress_file(str(output_mp4_path))
        return output_mp4_path
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if ctrl is not None and not work_dir.exists():
            ctrl.unregister_temp_dir(str(work_dir))
