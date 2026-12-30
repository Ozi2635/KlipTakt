"""Unified UTC ISO-8601 diagnostic and crash logging to logs/klipTakt.log with size rotation."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import threading

from core import PROJECT_ROOT

_DEFAULT_DIAG_LOG_PATH = PROJECT_ROOT / "logs" / "klipTakt.log"
DIAG_LOG_PATH = _DEFAULT_DIAG_LOG_PATH
LOG_PATH_ENV_VAR = "KLIPTAKT_LOG_PATH"

DEFAULT_MAX_LOG_BYTES = 2 * 1024 * 1024  # 2 MB
DEFAULT_LOG_BACKUP_COUNT = 2

_LOG_LOCK = threading.Lock()
_HANDLER: RotatingFileHandler | None = None
_HANDLER_KEY: tuple[str, int, int] | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_diag_log_path() -> Path:
    """Resolve the active log path.

    Priority:
    1. Explicit monkeypatch / override of module-level ``DIAG_LOG_PATH``
    2. ``KLIPTAKT_LOG_PATH`` environment variable (used by pytest isolation)
    3. Default ``logs/klipTakt.log``
    """
    current = Path(DIAG_LOG_PATH)
    if current != _DEFAULT_DIAG_LOG_PATH:
        return current
    env_override = os.environ.get(LOG_PATH_ENV_VAR, "").strip()
    if env_override:
        return Path(env_override)
    return _DEFAULT_DIAG_LOG_PATH


def close_diag_log_handlers() -> None:
    """Close and release any open RotatingFileHandler (safe for Windows test cleanup)."""
    global _HANDLER, _HANDLER_KEY
    with _LOG_LOCK:
        if _HANDLER is not None:
            try:
                _HANDLER.close()
            except OSError:
                pass
            _HANDLER = None
            _HANDLER_KEY = None


def _get_or_create_handler(target_path: Path) -> RotatingFileHandler:
    global _HANDLER, _HANDLER_KEY
    max_bytes = max(1, int(DEFAULT_MAX_LOG_BYTES))
    backup_count = max(0, int(DEFAULT_LOG_BACKUP_COUNT))
    key = (str(target_path.resolve()), max_bytes, backup_count)
    if _HANDLER is None or _HANDLER_KEY != key:
        if _HANDLER is not None:
            try:
                _HANDLER.close()
            except OSError:
                pass
        target_path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            filename=str(target_path),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
            delay=True,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        _HANDLER = handler
        _HANDLER_KEY = key
    return _HANDLER


def _emit_log_payload(payload: str) -> None:
    with _LOG_LOCK:
        try:
            target = get_diag_log_path()
            target.parent.mkdir(parents=True, exist_ok=True)
            handler = _get_or_create_handler(target)
            record = logging.LogRecord(
                name="kliptakt.diag",
                level=logging.INFO,
                pathname=__file__,
                lineno=0,
                msg=payload,
                args=(),
                exc_info=None,
            )
            handler.emit(record)
        except OSError:
            pass


def append_diag_log(entry: str) -> None:
    """Append a single UTC ISO-8601 diagnostic line to the active rotating log."""
    clean = str(entry or "").replace("\r", " ").replace("\n", " ").strip()
    if not clean:
        return
    _emit_log_payload(f"{_utc_now_iso()} {clean}")


def append_crash_log(context: str, tb_text: str) -> None:
    """Append a UTC ISO-8601 crash header and indented traceback block to the active rotating log."""
    clean_ctx = str(context or "unhandled").replace("\r", " ").replace("\n", " ").strip()
    indented = "\n".join(f"  {line}" for line in str(tb_text or "").rstrip().splitlines())
    header = f"{_utc_now_iso()} crash context={clean_ctx}"
    payload = f"{header}\n{indented}" if indented else header
    _emit_log_payload(payload)
