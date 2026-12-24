# -*- coding: utf-8 -*-
"""Centralized cooperative cancellation, subprocess tracking, and artifact cleanup."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from datetime import datetime
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOG_PATH = os.path.join(_PROJECT_ROOT, "logs", "klipTakt.log")


class OperationCancelled(Exception):
    """Raised when a running job is cancelled by the user."""

    def __init__(self, stage: str = "", message: str = "Operation cancelled"):
        self.stage = str(stage or "").strip() or "unknown"
        super().__init__(f"{message} (stage={self.stage})")


def terminate_proc_safely(proc: Optional[subprocess.Popen], grace_sec: float = 2.0) -> None:
    """Terminate a subprocess gracefully, escalating to kill() after grace_sec."""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return

    try:
        proc.terminate()
    except Exception:
        pass

    deadline = time.monotonic() + max(0.05, float(grace_sec))
    while time.monotonic() < deadline:
        try:
            if proc.poll() is not None:
                return
        except Exception:
            return
        time.sleep(0.05)

    try:
        if proc.poll() is None:
            proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=1.0)
    except Exception:
        pass


class ProcessController:
    """Tracks cancellation state, active subprocesses, temp dirs, and partial outputs."""

    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._active_procs: set[subprocess.Popen] = set()
        self._temp_dirs: set[str] = set()
        self._in_progress_files: set[str] = set()
        self._current_stage: str = "init"
        self._cancelled_stage: Optional[str] = None
        self._logged_cancel: bool = False

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def current_stage(self) -> str:
        with self._lock:
            return self._current_stage

    @property
    def cancelled_stage(self) -> str:
        with self._lock:
            return self._cancelled_stage or self._current_stage or "unknown"

    def set_stage(self, stage: str) -> None:
        clean = str(stage or "").strip()
        if not clean:
            return
        with self._lock:
            self._current_stage = clean

    def check_cancelled(self, stage: Optional[str] = None) -> None:
        if stage:
            self.set_stage(stage)
        if self.cancel_event.is_set():
            with self._lock:
                if self._cancelled_stage is None:
                    self._cancelled_stage = str(stage or self._current_stage or "unknown")
                eff_stage = self._cancelled_stage
            raise OperationCancelled(eff_stage)

    def register_proc(self, proc: Optional[subprocess.Popen]) -> None:
        if proc is None:
            return
        should_kill = False
        with self._lock:
            if self.cancel_event.is_set():
                should_kill = True
            else:
                self._active_procs.add(proc)
        if should_kill:
            terminate_proc_safely(proc, grace_sec=0.5)

    def unregister_proc(self, proc: Optional[subprocess.Popen]) -> None:
        if proc is None:
            return
        with self._lock:
            self._active_procs.discard(proc)

    def register_temp_dir(self, path: Optional[str]) -> None:
        if not path:
            return
        norm = os.path.normpath(os.path.abspath(str(path)))
        with self._lock:
            self._temp_dirs.add(norm)

    def unregister_temp_dir(self, path: Optional[str]) -> None:
        if not path:
            return
        norm = os.path.normpath(os.path.abspath(str(path)))
        with self._lock:
            self._temp_dirs.discard(norm)

    def register_in_progress_file(self, path: Optional[str]) -> None:
        if not path:
            return
        norm = os.path.normpath(os.path.abspath(str(path)))
        with self._lock:
            self._in_progress_files.add(norm)

    def unregister_in_progress_file(self, path: Optional[str]) -> None:
        if not path:
            return
        norm = os.path.normpath(os.path.abspath(str(path)))
        with self._lock:
            self._in_progress_files.discard(norm)

    def cancel(self, stage: Optional[str] = None, grace_sec: float = 2.0) -> None:
        """Signal cancellation and terminate all active subprocesses without blocking UI."""
        with self._lock:
            if not self.cancel_event.is_set():
                self._cancelled_stage = str(stage or self._current_stage or "unknown")
            self.cancel_event.set()
            procs = list(self._active_procs)

        for proc in procs:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass

        if procs:
            def _reap() -> None:
                deadline = time.monotonic() + max(0.1, float(grace_sec))
                for p in procs:
                    rem = max(0.05, deadline - time.monotonic())
                    terminate_proc_safely(p, grace_sec=rem)

            t = threading.Thread(target=_reap, daemon=True, name="klipTakt-cancel-reaper")
            t.start()

    def cleanup_artifacts(self) -> None:
        """Remove tracked temp directories and incomplete output files."""
        with self._lock:
            files = list(self._in_progress_files)
            dirs = list(self._temp_dirs)
            self._in_progress_files.clear()
            self._temp_dirs.clear()

        for fp in files:
            for _ in range(5):
                try:
                    if os.path.isfile(fp) or os.path.islink(fp):
                        os.remove(fp)
                    break
                except OSError:
                    time.sleep(0.1)

        for dp in dirs:
            for _ in range(5):
                try:
                    if os.path.isdir(dp):
                        shutil.rmtree(dp, ignore_errors=False)
                    break
                except OSError:
                    time.sleep(0.1)
            if os.path.isdir(dp):
                shutil.rmtree(dp, ignore_errors=True)

    def log_cancelled(self, stage: Optional[str] = None) -> None:
        """Append a single diagnostic cancellation line to logs/klipTakt.log."""
        with self._lock:
            if self._logged_cancel:
                return
            self._logged_cancel = True
            eff = str(stage or self._cancelled_stage or self._current_stage or "unknown").strip()
            eff = eff.replace("\n", " ").replace("\r", " ")

        try:
            os.makedirs(os.path.dirname(_LOG_PATH), exist_ok=True)
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(f"[{ts}] job_cancelled stage={eff}\n")
        except Exception:
            pass


_global_lock = threading.Lock()
_active_controller: Optional[ProcessController] = None


def set_active_controller(ctrl: Optional[ProcessController]) -> None:
    global _active_controller
    with _global_lock:
        _active_controller = ctrl


def get_active_controller() -> Optional[ProcessController]:
    with _global_lock:
        return _active_controller


def check_cancelled(stage: Optional[str] = None, controller: Optional[ProcessController] = None) -> None:
    ctrl = controller if controller is not None else get_active_controller()
    if ctrl is not None:
        ctrl.check_cancelled(stage)


def wait_proc_cancellable(
    proc: subprocess.Popen,
    timeout_sec: Optional[float] = None,
    stage: str = "",
    controller: Optional[ProcessController] = None,
    poll_interval: float = 0.1,
) -> int:
    """Wait for a Popen process while checking cancellation and optional timeout."""
    ctrl = controller if controller is not None else get_active_controller()
    if ctrl is not None and stage:
        ctrl.set_stage(stage)

    start = time.monotonic()
    interval = max(0.02, float(poll_interval))
    while True:
        rc = proc.poll()
        if rc is not None:
            return rc

        if ctrl is not None and ctrl.is_cancelled:
            terminate_proc_safely(proc, grace_sec=2.0)
            ctrl.check_cancelled(stage or None)

        if timeout_sec is not None and (time.monotonic() - start) >= float(timeout_sec):
            terminate_proc_safely(proc, grace_sec=2.0)
            raise subprocess.TimeoutExpired(cmd=getattr(proc, "args", "subprocess"), timeout=timeout_sec)

        time.sleep(interval)
