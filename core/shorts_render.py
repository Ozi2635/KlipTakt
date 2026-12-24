"""FFmpeg 16:9 -> 9:16 (1080x1920) center crop, +0.5s end breathing room,
HUD-friendly .ass subtitle burning, and companion .txt metadata writer.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
from typing import Any

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.shorts_ai import SelectedShortClip

END_BREATHING_PAD_SEC = 0.5


def render_short_video(
    source_video: Path,
    clip: SelectedShortClip,
    ass_subtitle_path: Path,
    output_mp4_path: Path,
    burn_subtitles: bool = True,
    audio_stream_indices: list[int] | None = None,
) -> Path:
    """Cut clip (+0.5s end pad, max 59.8s), center-crop 16:9 -> 9:16 (1080x1920),
    mix selected audio streams into a single stereo track, and burn .ass subtitles.
    """
    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    raw_duration = (clip.end_sec - clip.start_sec) + END_BREATHING_PAD_SEC
    duration_sec = min(59.8, round(max(1.0, raw_duration), 3))

    filters = [
        "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos",
        "crop=1080:1920:(iw-1080)/2:(ih-1920)/2",
        "setsar=1",
    ]

    # Run FFmpeg with cwd=ass_subtitle_path.parent and pure filename so Windows drive colons (C:/D:)
    # or non-ASCII parent folders never break libass filter parsing.
    run_cwd: Path | None = None
    if burn_subtitles and ass_subtitle_path.is_file():
        run_cwd = ass_subtitle_path.resolve().parent
        filters.append(f"ass={ass_subtitle_path.name}")

    vf_expr = ",".join(filters)
    unique_streams = list(
        dict.fromkeys(int(i) for i in (audio_stream_indices or []) if int(i) >= 0)
    )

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
            str(output_mp4_path.resolve()),
        ]
    )

    res = subprocess.run(
        cmd,
        cwd=str(run_cwd) if run_cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=SUBPROCESS_FLAGS,
    )
    if res.returncode != 0 or not output_mp4_path.is_file():
        err_tail = "\n".join(res.stderr.splitlines()[-20:])
        raise RuntimeError(f"FFmpeg Shorts render failed ({output_mp4_path.name}):\n{err_tail}")

    return output_mp4_path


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
    tmp_dir: Path | None = None,
) -> Path:
    """Render each montage micro-hit to 1080x1920 (mixed Game+Mic stereo, no music)
    and concatenate them losslessly via FFmpeg concat demuxer.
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
    unique_streams = list(
        dict.fromkeys(int(i) for i in (audio_stream_indices or []) if int(i) >= 0)
    )

    def _run_in_dir(work_dir: Path) -> Path:
        seg_paths: list[Path] = []
        for idx, hit in enumerate(hits, start=1):
            s_sec = max(0.0, float(hit.start_sec))
            e_sec = float(hit.end_sec)
            dur_sec = max(0.5, round(e_sec - s_sec, 3))
            seg_path = work_dir / f"montage_seg_{idx:02d}.mp4"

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
                    str(seg_path.resolve()),
                ]
            )
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=SUBPROCESS_FLAGS,
            )
            if res.returncode != 0 or not seg_path.is_file():
                err_tail = "\n".join(res.stderr.splitlines()[-20:])
                raise RuntimeError(
                    f"FFmpeg montage segment failed ({seg_path.name}):\n{err_tail}"
                )
            seg_paths.append(seg_path)

        concat_list = work_dir / "montage_concat.txt"
        lines = [
            "file '" + str(p.resolve()).replace("'", "'\\''") + "'"
            for p in seg_paths
        ]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cat_cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list.resolve()),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_mp4_path),
        ]
        cat_res = subprocess.run(
            cat_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=SUBPROCESS_FLAGS,
        )
        if cat_res.returncode != 0 or not output_mp4_path.is_file():
            err_tail = "\n".join(cat_res.stderr.splitlines()[-20:])
            raise RuntimeError(
                f"FFmpeg montage concat failed ({output_mp4_path.name}):\n{err_tail}"
            )
        return output_mp4_path

    if tmp_dir is not None:
        sub_dir = Path(tmp_dir) / f"_montage_{output_mp4_path.stem}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        return _run_in_dir(sub_dir)

    with tempfile.TemporaryDirectory() as auto_tmp:
        return _run_in_dir(Path(auto_tmp))
