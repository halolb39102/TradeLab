"""Small process heartbeat used by the read-only local dashboard."""
from __future__ import annotations

import atexit
import os
import signal
import socket
import threading
import uuid
from pathlib import Path
from typing import Any

from store import (
    heartbeat_runtime_process,
    start_runtime_process,
    stop_runtime_process,
    stop_workflow_status,
    upsert_workflow_status,
)

RUNTIME_ID_ENV = "TRADINGBOT_RUNTIME_ID"
RUNTIME_DB_ENV = "TELEMETRY_DB"


class RuntimeMonitor:
    def __init__(self, db: str | Path, command: str, interval_seconds: float = 15.0) -> None:
        self.db = str(db)
        self.command = command
        self.interval_seconds = max(5.0, float(interval_seconds))
        self.owner_pid = os.getpid()
        self.process_id = f"{self.owner_pid}-{uuid.uuid4().hex[:12]}"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._previous_signal_handlers: dict[int, Any] = {}

    def start(self) -> "RuntimeMonitor":
        os.environ[RUNTIME_ID_ENV] = self.process_id
        os.environ[RUNTIME_DB_ENV] = self.db
        start_runtime_process(
            self.db,
            process_id=self.process_id,
            pid=self.owner_pid,
            hostname=socket.gethostname(),
            command=self.command,
            stage=self.command,
        )
        self._thread = threading.Thread(
            target=self._heartbeat_loop,
            name="tradingbot-runtime-heartbeat",
            daemon=True,
        )
        self._thread.start()
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous_signal_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, self._handle_signal)
        atexit.register(self.stop)
        return self

    def _handle_signal(self, signum, frame) -> None:
        self.stop(status="stopped", detail=f"received signal {signum}")
        previous = self._previous_signal_handlers.get(signum)
        if callable(previous):
            previous(signum, frame)
        elif signum == signal.SIGINT:
            signal.default_int_handler(signum, frame)
        else:
            raise SystemExit(128 + int(signum))

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                heartbeat_runtime_process(self.db, process_id=self.process_id)
            except Exception:
                # Monitoring must never stop a research run.
                continue

    def stop(self, status: str = "stopped", detail: str = "") -> None:
        # Forked workers inherit this object but do not own the root process row.
        if self._closed or os.getpid() != self.owner_pid:
            return
        self._closed = True
        self._stop.set()
        try:
            stop_runtime_process(
                self.db,
                process_id=self.process_id,
                status=status,
                detail=detail,
            )
            stop_workflow_status(
                self.db,
                process_id=self.process_id,
                status=status,
                detail=detail or None,
            )
        except Exception:
            pass


def start_runtime_monitor(db: str | Path, command: str) -> RuntimeMonitor:
    return RuntimeMonitor(db, command).start()


def set_runtime_stage(
    stage: str,
    *,
    detail: str = "",
    workflow_id: str = "",
    builder_number: int = 0,
) -> None:
    """Update either the root process or one real Workflow A/B child lane."""
    process_id = os.environ.get(RUNTIME_ID_ENV, "")
    if not process_id:
        return
    try:
        db = os.environ.get(RUNTIME_DB_ENV, "results.db")
        if workflow_id:
            # Workflow workers share the root process id. Keep independent A/B
            # rows so concurrent children never overwrite each other's stage.
            # If the root process is gone (orphaned worker), the heartbeat is
            # refused and the lane must not be resurrected either.
            if not heartbeat_runtime_process(db, process_id=process_id):
                return
            upsert_workflow_status(
                db,
                process_id=process_id,
                workflow_id=workflow_id,
                stage=stage,
                builder_number=builder_number,
                detail=detail,
            )
        else:
            heartbeat_runtime_process(
                db,
                process_id=process_id,
                stage=stage,
                detail=detail,
            )
    except Exception:
        pass


def finish_workflow(workflow_id: str, *, status: str = "completed", detail: str = "") -> None:
    """Mark one child lane complete without stopping the continuous root loop."""
    process_id = os.environ.get(RUNTIME_ID_ENV, "")
    if not process_id:
        return
    try:
        stop_workflow_status(
            os.environ.get(RUNTIME_DB_ENV, "results.db"),
            process_id=process_id,
            workflow_id=workflow_id,
            status=status,
            detail=detail or None,
        )
    except Exception:
        pass
