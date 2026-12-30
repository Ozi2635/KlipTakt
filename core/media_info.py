"""Lightweight multi-clip media metadata inspection, creation-time / natural-filename sorting,
and default timeline format helpers for multi-clip vlog workflows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from core import SUBPROCESS_FLAGS, ensure_ffmpeg_in_path


@dataclass(frozen=True)
class TimelineFormat:
    """Default or user-selected sequence resolution and rational frame rate."""

    width: int
    height: int
    fps: float
    fps_num: int
    fps_den: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


@dataclass(frozen=True)
class ClipMeta:
    """Compact per-clip metadata summary for multi-clip vlog inspection and sorting."""

    path: Path
    filename: str
    duration_sec: float
    width: int
    height: int
    fps: float
    fps_num: int
    fps_den: int
    audio_track_count: int
    creation_time: datetime
    creation_time_source: str  # "metadata" | "mtime"
    is_vfr: bool = False


def parse_rational_fps(
    rate_value: float | int | str | Fraction | tuple[int, int] | None,
    fallback: tuple[int, int] = (60, 1),
) -> tuple[int, int, float]:
    """Convert rational string ('30000/1001'), float (29.97, 59.94, 60.0), or tuple into (num, den, float)."""
    if isinstance(rate_value, tuple) and len(rate_value) == 2:
        num, den = int(rate_value[0]), int(rate_value[1])
        if num > 0 and den > 0:
            return num, den, round(num / den, 4)
    if isinstance(rate_value, Fraction):
        if rate_value.numerator > 0 and rate_value.denominator > 0:
            return (
                int(rate_value.numerator),
                int(rate_value.denominator),
                round(float(rate_value), 4),
            )
    if isinstance(rate_value, str):
        clean = rate_value.strip()
        if "/" in clean:
            n_s, d_s = clean.split("/", 1)
            try:
                n_i, d_i = int(n_s.strip()), int(d_s.strip())
                if n_i > 0 and d_i > 0:
                    return n_i, d_i, round(n_i / d_i, 4)
            except ValueError:
                pass
        if clean:
            try:
                rate_value = float(clean)
            except ValueError:
                rate_value = None

    if isinstance(rate_value, (int, float)) and float(rate_value) > 0.0:
        val = float(rate_value)
        # Snap common NTSC fractional frame rates to exact 1001 denominators
        for nom in (24, 30, 48, 60, 120):
            ntsc_val = (nom * 1000.0) / 1001.0
            if abs(val - ntsc_val) <= 0.02 and abs(val - nom) > 0.005:
                return nom * 1000, 1001, round(ntsc_val, 4)
        if abs(val - round(val)) <= 1e-3:
            iv = max(1, int(round(val)))
            return iv, 1, float(iv)
        frac = Fraction(str(round(val, 4))).limit_denominator(10000)
        if frac.numerator > 0 and frac.denominator > 0:
            return int(frac.numerator), int(frac.denominator), round(float(frac), 4)

    fb_n, fb_d = fallback
    return fb_n, fb_d, round(fb_n / max(1, fb_d), 4)


def detect_is_vfr(
    r_frame_rate: float | int | str | Fraction | tuple[int, int] | None,
    avg_frame_rate: float | int | str | Fraction | tuple[int, int] | None,
) -> bool:
    """Return True when r_frame_rate and avg_frame_rate diverge enough to indicate VFR."""
    r_num, _r_den, r_fps = parse_rational_fps(r_frame_rate, fallback=(0, 1))
    a_num, _a_den, a_fps = parse_rational_fps(avg_frame_rate, fallback=(0, 1))
    if r_num > 0 and a_num > 0:
        rel_diff = abs(r_fps - a_fps) / max(r_fps, a_fps, 1e-6)
        if rel_diff >= 0.03 and abs(r_fps - a_fps) >= 0.75:
            return True
    return False


def _parse_iso_creation_time(raw_str: str | None) -> datetime | None:
    """Parse FFmpeg / QuickTime ISO-8601 creation_time tag into a UTC-aware datetime."""
    if not raw_str:
        return None
    clean = str(raw_str).strip()
    if not clean:
        return None
    if clean.endswith("Z") or clean.endswith("z"):
        clean = clean[:-1] + "+00:00"
    # Normalize trailing +0300 -> +03:00 for Python fromisoformat compatibility
    m_tz = re.search(r"([+-]\d{2})(\d{2})$", clean)
    if m_tz:
        clean = f"{clean[:m_tz.start()]}{m_tz.group(1)}:{m_tz.group(2)}"
    try:
        dt = datetime.fromisoformat(clean)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt


def _extract_creation_time_tag(raw_probe: dict[str, Any]) -> datetime | None:
    tag_keys = ("creation_time", "com.apple.quicktime.creationdate", "date")

    def _search_tags(tags: dict[str, Any] | None) -> datetime | None:
        if not isinstance(tags, dict):
            return None
        lowered = {str(k).strip().lower(): v for k, v in tags.items()}
        for tk in tag_keys:
            if tk in lowered:
                parsed = _parse_iso_creation_time(str(lowered[tk]))
                if parsed is not None:
                    return parsed
        return None

    fmt_dt = _search_tags((raw_probe.get("format") or {}).get("tags"))
    if fmt_dt is not None:
        return fmt_dt

    for stream in raw_probe.get("streams") or []:
        st_dt = _search_tags(stream.get("tags"))
        if st_dt is not None:
            return st_dt
    return None


def _run_ffprobe_raw(video_path: Path) -> dict[str, Any]:
    _, ffprobe_bin = ensure_ffmpeg_in_path()
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path.resolve()),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        creationflags=SUBPROCESS_FLAGS,
    )
    return json.loads(res.stdout)


def probe_clip_metadata(video_path: Path | str) -> ClipMeta:
    """Inspect a single video file via ffprobe and build a lightweight ClipMeta summary."""
    resolved = Path(video_path).resolve()
    raw = _run_ffprobe_raw(resolved)

    duration_sec = round(float((raw.get("format") or {}).get("duration") or 0.0), 3)
    width = 1920
    height = 1080
    fps_num, fps_den, fps_val = 60, 1, 60.0
    is_vfr = False
    has_video = False
    audio_track_count = 0
    nb_frames = 0

    for stream in raw.get("streams") or []:
        ctype = stream.get("codec_type")
        if ctype == "video" and not has_video:
            has_video = True
            width = int(stream.get("width") or 1920)
            height = int(stream.get("height") or 1080)
            r_rate = stream.get("r_frame_rate")
            avg_rate = stream.get("avg_frame_rate")

            r_num, r_den, r_fps = parse_rational_fps(r_rate, fallback=(0, 1))
            a_num, a_den, a_fps = parse_rational_fps(avg_rate, fallback=(0, 1))
            is_vfr = detect_is_vfr(r_rate, avg_rate)

            # Guard against container timebase spikes (e.g. 90000/1) when avg_frame_rate is realistic
            if r_num > 0 and (r_fps <= 240.0 or a_num <= 0):
                fps_num, fps_den, fps_val = r_num, r_den, r_fps
            elif a_num > 0:
                fps_num, fps_den, fps_val = a_num, a_den, a_fps

            if stream.get("nb_frames"):
                try:
                    nb_frames = int(stream["nb_frames"])
                except (TypeError, ValueError):
                    nb_frames = 0
        elif ctype == "audio":
            audio_track_count += 1

    if duration_sec <= 0.0 and nb_frames > 0 and fps_val > 0.0:
        duration_sec = round(nb_frames / fps_val, 3)

    meta_dt = _extract_creation_time_tag(raw)
    if meta_dt is not None:
        creation_time = meta_dt
        creation_source = "metadata"
    else:
        try:
            mtime = resolved.stat().st_mtime
        except OSError:
            mtime = 0.0
        creation_time = datetime.fromtimestamp(mtime, tz=timezone.utc)
        creation_source = "mtime"

    return ClipMeta(
        path=resolved,
        filename=resolved.name,
        duration_sec=duration_sec,
        width=width,
        height=height,
        fps=fps_val,
        fps_num=fps_num,
        fps_den=fps_den,
        audio_track_count=audio_track_count,
        creation_time=creation_time,
        creation_time_source=creation_source,
        is_vfr=is_vfr,
    )


def natural_filename_key(filename: str) -> tuple[tuple[int, int | str], ...]:
    """Natural alphanumeric key so 'clip_2.mp4' sorts before 'clip_10.mp4' without int/str TypeError."""
    parts = re.split(r"(\d+)", str(filename or "").casefold())
    key: list[tuple[int, int | str]] = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            key.append((0, int(part)))
        else:
            key.append((1, part))
    return tuple(key)


def sort_clips_by_filename(clips: Sequence[ClipMeta]) -> list[ClipMeta]:
    """Sort clips in natural numerical filename order ('clip_2.mp4' < 'clip_10.mp4')."""
    return sorted(
        clips,
        key=lambda c: (natural_filename_key(c.filename), str(c.path)),
    )


def sort_clips_by_creation_time(clips: Sequence[ClipMeta]) -> list[ClipMeta]:
    """Sort clips chronologically by creation_time, breaking same-second ties deterministically by filename."""
    return sorted(
        clips,
        key=lambda c: (
            int(math.floor(c.creation_time.timestamp())),
            natural_filename_key(c.filename),
            str(c.path),
        ),
    )


def get_default_timeline_format(clips: Sequence[ClipMeta]) -> TimelineFormat:
    """Return the first clip's resolution and rational FPS as the default sequence format."""
    if not clips:
        return TimelineFormat(width=1920, height=1080, fps=60.0, fps_num=60, fps_den=1)
    first = clips[0]
    return TimelineFormat(
        width=int(first.width),
        height=int(first.height),
        fps=float(first.fps),
        fps_num=int(first.fps_num),
        fps_den=int(first.fps_den),
    )


_GENERIC_SYSTEM_FOLDERS: frozenset[str] = frozenset(
    {
        "desktop",
        "masaustu",
        "downloads",
        "indirilenler",
        "videos",
        "videolar",
        "documents",
        "belgeler",
        "movies",
        "filmler",
        "pictures",
        "resimler",
        "dcim",
        "recordings",
        "kayitlar",
        "captures",
        "obs",
        "output",
        "temp",
        "tmp",
        "users",
        "home",
        "media",
        "clips",
        "footage",
    }
)

_WINDOWS_FORBIDDEN_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]+')
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


def _fold_folder_key(folder_name: str) -> str:
    """Fold Turkish/Latin diacritics and case so 'Masaüstü'/'İndirilenler' match reliably."""
    tr_map = str.maketrans(
        {
            "İ": "i",
            "I": "i",
            "ı": "i",
            "Ü": "u",
            "ü": "u",
            "Ö": "o",
            "ö": "o",
            "Ş": "s",
            "ş": "s",
            "Ç": "c",
            "ç": "c",
            "Ğ": "g",
            "ğ": "g",
        }
    )
    folded = folder_name.strip().translate(tr_map).casefold()
    # Strip combining marks (e.g. U+0307 from 'İ'.lower())
    return "".join(ch for ch in folded if ord(ch) < 0x300 or ord(ch) > 0x36F)


def sanitize_project_name(
    name: str | None,
    fallback: str = "kliptakt_project",
) -> str:
    """Clean a user-supplied or suggested project name for Windows/macOS/Linux filenames."""
    raw = str(name or "").strip()
    cleaned = _WINDOWS_FORBIDDEN_RE.sub("_", raw)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"[\s_]*_[\s_]*", "_", cleaned)
    cleaned = cleaned.strip(" ._")

    if not cleaned or cleaned.casefold() in _WINDOWS_RESERVED_NAMES:
        fb = _WINDOWS_FORBIDDEN_RE.sub("_", str(fallback or "")).strip(" ._")
        fb = re.sub(r"[\s_]*_[\s_]*", "_", fb).strip(" ._")
        return fb if (fb and fb.casefold() not in _WINDOWS_RESERVED_NAMES) else "kliptakt_project"
    return cleaned


def suggest_multiclip_project_name(
    clip_paths: Sequence[Path | str],
    date_str: str | None = None,
) -> str:
    """Suggest a smart default project/output name for multi-clip vlog sessions.
    - If all clips share one non-generic parent folder (not Desktop/Downloads/drive root/etc.),
      returns that folder's sanitized name.
    - Otherwise returns '{YYYY-MM-DD}_{N}clips'.
    """
    eff_date = (date_str or "").strip() or datetime.now().strftime("%Y-%m-%d")
    paths = [Path(p) for p in (clip_paths or [])]
    count = len(paths)
    fallback = f"{eff_date}_{count}clips" if count > 0 else f"{eff_date}_project"
    if count == 0:
        return sanitize_project_name(fallback, fallback="kliptakt_project")

    parent_keys = {os.path.normcase(str(p.parent)) for p in paths}
    if len(parent_keys) == 1:
        parent_dir = paths[0].parent
        folder_name = parent_dir.name.strip()
        is_root = (not folder_name) or (parent_dir.parent == parent_dir)
        if not is_root and _fold_folder_key(folder_name) not in _GENERIC_SYSTEM_FOLDERS:
            return sanitize_project_name(folder_name, fallback=fallback)

    return sanitize_project_name(fallback, fallback="kliptakt_project")
