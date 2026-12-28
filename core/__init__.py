"""KlipTakt core processing engines."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}

SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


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
