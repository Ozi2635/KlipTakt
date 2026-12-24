"""FFmpeg 16:9 -> 9:16 (1080x1920) center crop, +0.5s end breathing room,
HUD-friendly .ass subtitle burning, and companion .txt metadata writer.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.shorts_ai import SelectedShortClip

END_BREATHING_PAD_SEC = 0.5


def render_short_video(
    source_video: Path,
    clip: SelectedShortClip,
    ass_subtitle_path: Path,
    output_mp4_path: Path,
    burn_subtitles: bool = True,
) -> Path:
    """Cut clip (+0.5s end pad, max 59.8s), center-crop 16:9 -> 9:16 (1080x1920), and burn .ass subtitles."""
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

    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{clip.start_sec:.3f}",
        "-i",
        str(source_video.resolve()),
        "-t",
        f"{duration_sec:.3f}",
        "-vf",
        vf_expr,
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
        "-movflags",
        "+faststart",
        "-avoid_negative_ts",
        "make_zero",
        str(output_mp4_path.resolve()),
    ]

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
