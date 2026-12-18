"""Runs chemprop CLI commands as subprocesses, one worker thread per concurrency slot.

The UI never imports chemprop's training code in-process: a crashed or OOM-killed run must not
take the web server down with it, and the CLI is the supported, documented surface.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from .db import Database, now

logger = logging.getLogger(__name__)

LOG_NAME = "job.log"
# CSI sequences (colour, cursor moves) as written by Ray, Lightning and tqdm.
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# Log tail kept in memory so the UI can poll cheaply without re-reading large files.
TAIL_LINES = 400

# `python -m chemprop.cli.main` is not runnable: the module defines main() but has no
# `if __name__ == "__main__"` block, so it would import and exit 0 with no output.
_CLI_BOOTSTRAP = "import sys; from chemprop.cli.main import main; sys.argv[0] = 'chemprop'; main()"


def chemprop_command(argv: list[str]) -> list[str]:
    """The command that runs the chemprop CLI with ``argv``."""
    executable = shutil.which("chemprop")
    if executable:
        return [executable, *argv]
    return [sys.executable, "-c", _CLI_BOOTSTRAP, *argv]


class JobRunner:
    def __init__(
        self,
        db: Database,
        max_concurrent: int = 1,
        on_finish: Callable[[dict[str, Any], int], None] | None = None,
    ):
        self.db = db
        self.max_concurrent = max_concurrent
        self.on_finish = on_finish
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # lifecycle -------------------------------------------------------------------------------
    def start(self) -> None:
        self.db.fail_interrupted_jobs()
        for i in range(self.max_concurrent):
            t = threading.Thread(target=self._worker, name=f"chemprop-worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            procs = list(self._procs.items())
        for job_id, proc in procs:
            logger.info("Terminating job %s on shutdown", job_id)
            self._terminate(proc)
        for t in self._threads:
            t.join(timeout=5)

    # queue -----------------------------------------------------------------------------------
    def _worker(self) -> None:
        while not self._stop.is_set():
            job = self.db.claim_next_job()
            if job is None:
                self._stop.wait(1.0)
                continue
            try:
                self._run(job)
            except Exception:  # a worker thread must never die
                logger.exception("Job %s crashed the worker", job["id"])
                self.db.update(
                    "jobs",
                    job["id"],
                    status="failed",
                    error="Internal error while running the job (see server log)",
                    finished_at=now(),
                )

    def _run(self, job: dict[str, Any]) -> None:
        work_dir = Path(job["work_dir"])
        work_dir.mkdir(parents=True, exist_ok=True)
        argv = chemprop_command(job["argv"])
        log_path = work_dir / LOG_NAME

        env = dict(os.environ)
        # Lightning's progress bar assumes a TTY; plain lines are what we want in a log file.
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("TQDM_DISABLE", "1")

        logger.info("Job %s starting: %s", job["id"], " ".join(argv))
        with log_path.open("w", encoding="utf-8") as log_file:
            log_file.write(f"$ chemprop {' '.join(job['argv'])}\n\n")
            log_file.flush()
            proc = subprocess.Popen(
                argv,
                cwd=work_dir,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,  # so we can signal the whole process group
            )
            with self._lock:
                self._procs[job["id"]] = proc
            try:
                returncode = proc.wait()
            finally:
                with self._lock:
                    self._procs.pop(job["id"], None)

        job = self.db.get("jobs", job["id"]) or job
        if job["status"] == "cancelled":
            logger.info("Job %s was cancelled", job["id"])
            return

        if returncode == 0:
            self.db.update("jobs", job["id"], status="succeeded", finished_at=now())
        else:
            self.db.update(
                "jobs",
                job["id"],
                status="failed",
                error=self._error_summary(log_path, returncode),
                finished_at=now(),
            )

        if self.on_finish is not None:
            try:
                self.on_finish(self.db.get("jobs", job["id"]) or job, returncode)
            except Exception as e:
                logger.exception("on_finish hook failed for job %s", job["id"])
                # The run itself finished; it is the bookkeeping that broke. Say so on the job
                # rather than leaving a successful run with nothing to show for it.
                self.db.update(
                    "jobs", job["id"], error=f"The run finished but could not be recorded: {e}"
                )

    # cancellation ----------------------------------------------------------------------------
    def cancel(self, job_id: str) -> bool:
        with self._lock:
            proc = self._procs.get(job_id)
        if proc is None:
            return False
        self.db.update("jobs", job_id, status="cancelled", finished_at=now())
        self._terminate(proc)
        return True

    @staticmethod
    def _terminate(proc: subprocess.Popen) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.monotonic() + 10
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    # log access ------------------------------------------------------------------------------
    @staticmethod
    def read_log(work_dir: Path, tail: int = TAIL_LINES) -> str:
        path = Path(work_dir) / LOG_NAME
        if not path.exists():
            return ""
        with path.open("r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        text = "".join(lines[-tail:] if tail else lines)
        # Ray and Lightning colour their output; the raw escapes only clutter the log pane.
        return ANSI_ESCAPE.sub("", text)

    @staticmethod
    def _error_summary(log_path: Path, returncode: int) -> str:
        """The last traceback or error line from the log, for the job list."""
        text = JobRunner.read_log(log_path.parent, tail=80)
        interesting = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
            and ("Error" in line or "error:" in line or "Exception" in line or "Traceback" in line)
        ]
        if interesting:
            return interesting[-1][:500]
        if returncode < 0:
            return f"Process terminated by signal {-returncode} (often out of memory)"
        return f"chemprop exited with code {returncode}"
