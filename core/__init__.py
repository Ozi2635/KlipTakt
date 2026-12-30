"""KlipTakt core processing engines."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

DEFAULT_CACHE_MAX_AGE_DAYS = 30
DEFAULT_CACHE_MAX_TOTAL_BYTES = 100 * 1024 * 1024  # 100 MB

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}

SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def prune_analysis_cache(
    cache_dir: Path | None = None,
    max_age_days: float | None = DEFAULT_CACHE_MAX_AGE_DAYS,
    max_total_bytes: int | None = DEFAULT_CACHE_MAX_TOTAL_BYTES,
    protected_paths: Sequence[Path | str] | None = None,
    now_ts: float | None = None,
) -> tuple[int, int]:
    """Safely prune stale/oversized top-level *.json files inside `.cache` using age + LRU size cap.

    Safety boundaries:
    - Operates ONLY on direct top-level regular ``*.json`` files inside ``cache_dir``
      (never follows symlinks, never enters ``thumbs/`` or subdirectories, never touches non-JSON files).
    - Never deletes any file listed in ``protected_paths``.
    - Returns ``(deleted_count, deleted_bytes)``.
    """
    target = (Path(cache_dir) if cache_dir is not None else CACHE_DIR).resolve()
    if not target.is_dir():
        return 0, 0

    protected_norm: set[str] = set()
    for p in protected_paths or ():
        try:
            protected_norm.add(os.path.normcase(str(Path(p).resolve())))
        except OSError:
            continue

    now_sec = time.time() if now_ts is None else float(now_ts)
    cutoff_ns: int | None = None
    if max_age_days is not None and max_age_days >= 0:
        cutoff_ns = int((now_sec - float(max_age_days) * 86400.0) * 1_000_000_000)

    candidates: list[tuple[int, int, Path]] = []
    protected_bytes = 0

    try:
        entries = list(target.iterdir())
    except OSError:
        return 0, 0

    for entry in entries:
        try:
            if entry.is_symlink() or not entry.is_file():
                continue
            if entry.suffix.lower() != ".json":
                continue
            resolved = entry.resolve()
            if resolved.parent != target:
                continue
            st = resolved.stat()
        except OSError:
            continue

        norm_key = os.path.normcase(str(resolved))
        if norm_key in protected_norm:
            protected_bytes += st.st_size
            continue
        candidates.append((st.st_mtime_ns, st.st_size, resolved))

    deleted_count = 0
    deleted_bytes = 0
    survivors: list[tuple[int, int, Path]] = []

    # 1) Age-based expiration
    for mtime_ns, size, path in candidates:
        if cutoff_ns is not None and mtime_ns < cutoff_ns:
            try:
                path.unlink()
                deleted_count += 1
                deleted_bytes += size
                continue
            except OSError:
                pass
        survivors.append((mtime_ns, size, path))

    # 2) LRU total-size enforcement (oldest mtime_ns first)
    if max_total_bytes is not None and max_total_bytes >= 0:
        survivors.sort(key=lambda item: (item[0], str(item[2])))
        total_bytes = protected_bytes + sum(item[1] for item in survivors)
        for _mtime_ns, size, path in survivors:
            if total_bytes <= max_total_bytes:
                break
            try:
                path.unlink()
                deleted_count += 1
                deleted_bytes += size
                total_bytes -= size
            except OSError:
                continue

    return deleted_count, deleted_bytes


def open_path_in_file_manager(path: Path | str) -> None:
    """Open a file or folder in the OS native file manager (Windows/macOS/Linux)."""
    target = str(path)
    if sys.platform == "win32":
        os.startfile(target)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        subprocess.Popen(["xdg-open", target])


def get_unique_path(path: Path) -> Path:
    """Return `path` if it does not exist; otherwise append _2, _3, ... before extension."""
    target = Path(path)
    if not target.exists():
        return target
    is_dir = target.is_dir()
    counter = 2
    while True:
        if is_dir:
            candidate = target.with_name(f"{target.name}_{counter}")
        else:
            candidate = target.with_name(f"{target.stem}_{counter}{target.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def build_plan_cache_path(
    video_path: Path,
    plan_kind: str,
    cache_dir: Path | None = None,
) -> Path:
    """Build a collision-safe .cache plan path including a short file fingerprint."""
    target_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved = video_path.resolve()
    try:
        stat = resolved.stat()
        raw_key = f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}"
    except OSError:
        raw_key = str(resolved)
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:10]
    clean_kind = str(plan_kind or "rough").strip().lower()
    return target_dir / f"{video_path.stem}_{digest}_{clean_kind}_plan.json"


def ensure_ffmpeg_in_path() -> tuple[str, str]:
    """Locate ffmpeg and ffprobe on PATH or Windows WinGet packages directory."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin and ffprobe_bin:
        return ffmpeg_bin, ffprobe_bin

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        winget_dir = base / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.is_dir():
            candidates = sorted(winget_dir.rglob("ffmpeg.exe"), reverse=True)
            for candidate in candidates:
                bin_dir = candidate.parent
                probe_candidate = bin_dir / "ffprobe.exe"
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
                ffmpeg_bin = str(candidate)
                ffprobe_bin = str(probe_candidate) if probe_candidate.is_file() else shutil.which("ffprobe")
                if ffmpeg_bin and ffprobe_bin:
                    return ffmpeg_bin, ffprobe_bin

    if not ffmpeg_bin or not ffprobe_bin:
        hint = (
            "Install via kurulum.bat or 'winget install Gyan.FFmpeg'."
            if os.name == "nt"
            else "Install via your package manager (e.g. 'sudo apt install ffmpeg') or ./install_linux.sh."
        )
        raise EnvironmentError(f"FFmpeg / ffprobe not found on system PATH. {hint}")
    return ffmpeg_bin, ffprobe_bin
