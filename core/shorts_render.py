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
from core.shorts_ai import SelectedShortClip

END_BREATHING_PAD_SEC = 0.5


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
) -> Path:
    """Cut clip (+0.5s end pad, max 59.8s), reframe 16:9 -> 9:16 (1080x1920),
    mix selected audio streams (including optional 0-based secondary speech track) into a single
    stereo track, and burn .ass subtitles.
    All intermediate files live inside a pure-ASCII temp directory to prevent
    Windows emoji/special-character FFmpeg crashes.
    """
    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    output_mp4_path = output_mp4_path.resolve()
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    raw_duration = (clip.end_sec - clip.start_sec) + END_BREATHING_PAD_SEC
    duration_sec = min(59.8, round(max(1.0, raw_duration), 3))

    unique_streams = _resolve_audio_streams(audio_stream_indices, secondary_speech_track)
    valid_shots = [s for s in (reframe_shots or []) if float(s.end_sec) > float(s.start_sec)]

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
    if not valid_shots and facecam_layout is not None:
        from types import SimpleNamespace

        valid_shots = [
            SimpleNamespace(
                start_sec=0.0,
                end_sec=duration_sec,
                crop_x=float(facecam_layout.main_crop_x),
                layout_type="split_facecam",
                cam_box=tuple(facecam_layout.cam_box),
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
            for s in valid_shots
        )

        if len(valid_shots) >= 2 or has_special_layout:
            if len(valid_shots) == 1:
                fc_parts = _build_shot_filter_chain("0:v:0", 0, valid_shots[0], "vcat")
            else:
                split_labels = "".join(f"[vsrc{i}]" for i in range(len(valid_shots)))
                fc_parts = [f"[0:v:0]split={len(valid_shots)}{split_labels}"]
                for i, shot in enumerate(valid_shots):
                    s_t = max(0.0, float(shot.start_sec))
                    e_t = (
                        duration_sec
                        if i == len(valid_shots) - 1
                        else min(duration_sec, max(s_t + 0.1, float(shot.end_sec)))
                    )
                    fc_parts.append(f"[vsrc{i}]trim=start={s_t:.3f}:end={e_t:.3f},setpts=PTS-STARTPTS[vt{i}]")
                    fc_parts.extend(_build_shot_filter_chain(f"vt{i}", i, shot, f"vs{i}"))
                cat_in = "".join(f"[vs{i}]" for i in range(len(valid_shots)))
                fc_parts.append(f"{cat_in}concat=n={len(valid_shots)}:v=1:a=0[vcat]")

            if use_ass:
                fc_parts.append("[vcat]ass=sub_01.ass[vout]")
            else:
                fc_parts.append("[vcat]null[vout]")

            if len(unique_streams) >= 2:
                a_inputs = "".join(f"[0:a:{i}]" for i in unique_streams)
                fc_parts.append(
                    f"{a_inputs}amix=inputs={len(unique_streams)}:duration=longest:"
                    f"dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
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
                        "-map",
                        "[vout]",
                        "-map",
                        "0:a?",
                    ]
                )
        else:
            cx_expr = _crop_x_expr(float(valid_shots[0].crop_x)) if len(valid_shots) == 1 else "(iw-1080)/2"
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
                    f"dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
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
                        "-map",
                        "0:v:0",
                        "-map",
                        f"0:a:{unique_streams[0]}?",
                    ]
                )
            else:
                cmd.extend(["-vf", vf_expr])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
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
        )

        _run_ffmpeg_safe(
            cmd,
            work_dir=work_dir,
            label=output_mp4_path.name,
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
) -> Path:
    """Render each montage micro-hit to 1080x1920 (mixed Game+Mic[+Discord] stereo, no music,
    25-30ms afade) inside a pure-ASCII temp workspace and concatenate losslessly.
    """
    if not hits:
        raise ValueError("At least one montage hit is required.")

    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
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
        seg_paths: list[Path] = []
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
                    f"dropout_transition=0:normalize=0,alimiter=limit=0.95,{afade_expr}[aout]"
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
                        afade_expr,
                        "-map",
                        "0:v:0",
                        "-map",
                        f"0:a:{unique_streams[0]}?",
                    ]
                )
            else:
                cmd.extend(["-vf", vf_expr, "-af", afade_expr])

            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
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
            seg_paths.append(seg_path)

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
