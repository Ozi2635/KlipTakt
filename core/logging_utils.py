"""Unified UTC ISO-8601 diagnostic and crash logging to logs/klipTakt.log."""

from __future__ import annotations

from datetime import datetime, timezone

from core import PROJECT_ROOT

DIAG_LOG_PATH = PROJECT_ROOT / "logs" / "klipTakt.log"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_diag_log(entry: str) -> None:
    """Append a single UTC ISO-8601 diagnostic line to logs/klipTakt.log."""
    clean = str(entry or "").replace("\r", " ").replace("\n", " ").strip()
    if not clean:
        return
    try:
        DIAG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(DIAG_LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write(f"{_utc_now_iso()} {clean}\n")
    except OSError:
        pass


def append_crash_log(context: str, tb_text: str) -> None:
    """Append a UTC ISO-8601 crash header and indented traceback block to logs/klipTakt.log."""
    clean_ctx = str(context or "unhandled").replace("\r", " ").replace("\n", " ").strip()
    indented = "\n".join(f"  {line}" for line in str(tb_text or "").rstrip().splitlines())
    try:
        DIAG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(DIAG_LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write(f"{_utc_now_iso()} crash context={clean_ctx}\n")
            if indented:
                lf.write(f"{indented}\n")
    except OSError:
        pass
