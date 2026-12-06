import time
import uuid

from app.core.db import SessionLocal
from app.jobs.queue import append_log, heartbeat
from app.models import Job


class JobCancelled(Exception):
    pass


class JobContext:
    """Handed to handlers. Progress is written through a *separate* session so the
    handler's own unit of work can commit independently (and the UI sees live progress)."""

    def __init__(self, job_id: uuid.UUID, payload: dict, flush_every_s: float = 1.0):
        self.job_id = job_id
        self.payload = payload
        self._flush_every = flush_every_s
        self._last_flush = 0.0
        self._pending_log: list[str] = []
        self.total = self.processed = self.succeeded = self.failed = self.skipped = 0
        self.result: dict = {}

    def set_total(self, n: int) -> None:
        self.total = n
        self.flush(force=True)

    def tick(self, *, ok: int = 0, failed: int = 0, skipped: int = 0) -> None:
        self.processed += ok + failed + skipped
        self.succeeded += ok
        self.failed += failed
        self.skipped += skipped
        self.flush()

    def log(self, msg: str) -> None:
        self._pending_log.append(msg)
        self.flush()

    def check_cancel(self) -> None:
        with SessionLocal() as db:
            if heartbeat(db, self.job_id):
                raise JobCancelled()

    def flush(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_flush < self._flush_every:
            return
        self._last_flush = now
        with SessionLocal() as db:
            job = db.get(Job, self.job_id)
            if job is None:
                return
            job.total_items = max(self.total, self.processed)
            job.processed_items = self.processed
            job.succeeded_items = self.succeeded
            job.failed_items = self.failed
            job.skipped_items = self.skipped
            job.result = dict(self.result)
            for line in self._pending_log:
                append_log(job, line)
            self._pending_log.clear()
            db.commit()
            if job.cancel_requested:
                raise JobCancelled()

