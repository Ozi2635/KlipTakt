"""KlipTakt core processing engines."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}

SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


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
        raise EnvironmentError(
            "FFmpeg / ffprobe not found on system PATH. "
            "Install via kurulum.bat or 'winget install Gyan.FFmpeg'."
        )
    return ffmpeg_bin, ffprobe_bin
