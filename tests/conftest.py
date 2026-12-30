"""Shared pytest fixtures for test isolation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from core.logging_utils import LOG_PATH_ENV_VAR, close_diag_log_handlers


@pytest.fixture(autouse=True)
def _isolate_diag_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Route unpatched diagnostic/crash logs to a per-test temporary file so
    unit tests never pollute the real logs/klipTakt.log file.
    """
    monkeypatch.setenv(LOG_PATH_ENV_VAR, str(tmp_path / "klipTakt_test.log"))
    close_diag_log_handlers()
    try:
        yield
    finally:
        close_diag_log_handlers()
