import logging
import os
import socket
import threading
import traceback
import uuid

from app.core.config import get_settings
from app.core.db import SessionLocal
from app.jobs.context import JobCancelled, JobContext
from app.jobs.queue import append_log, claim_next, heartbeat, recover_stale
from app.jobs.registry import HANDLERS, load_handlers
from app.models import Job, JobStatus
from app.models.base import utcnow

log = logging.getLogger("cvf.worker")


class Worker:
    def __init__(self, queues: list[str] | None = None):
        s = get_settings()
        self.settings = s
        self.queues = queues or s.worker_queues
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
        self._stop = threading.Event()
        load_handlers()

    def stop(self) -> None:
        self._stop.set()

    def run_forever(self) -> None:
        log.info("worker started", extra={"worker_id": self.worker_id, "queues": self.queues})
        with SessionLocal() as db:
            n = recover_stale(db, self.settings.worker_stale_after_seconds)
            if n:
                log.warning("recovered stale jobs", extra={"count": n})
        idle_ticks = 0
        while not self._stop.is_set():
            if self.run_once():
                idle_ticks = 0
                continue
            idle_ticks += 1
            if idle_ticks % 30 == 0:
                with SessionLocal() as db:
                    recover_stale(db, self.settings.worker_stale_after_seconds)
            self._stop.wait(self.settings.worker_poll_seconds)
        log.info("worker stopped", extra={"worker_id": self.worker_id})

    def run_once(self) -> bool:
        with SessionLocal() as db:
            job = claim_next(db, self.worker_id, self.queues)
            if job is None:
                return False
            job_id, job_type, payload = job.id, job.type, dict(job.payload)
        self._execute(job_id, job_type, payload)
        return True

    def _execute(self, job_id: uuid.UUID, job_type: str, payload: dict) -> None:
        log.info("job started", extra={"job_id": str(job_id), "type": job_type})
        hb_stop = threading.Event()
        hb = threading.Thread(target=self._heartbeat_loop, args=(job_id, hb_stop), daemon=True)
        hb.start()
        ctx = JobContext(job_id, payload)
        status, error = JobStatus.SUCCEEDED, None
        try:
            fn = HANDLERS.get(job_type)
            if fn is None:
                raise RuntimeError(f"no handler registered for job type {job_type!r}")
            with SessionLocal() as db:
                fn(ctx, db)
        except JobCancelled:
            status = JobStatus.CANCELLED
        except Exception as e:  # noqa: BLE001 - record and surface every failure
            status, error = JobStatus.FAILED, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=8)}"
            log.exception("job failed", extra={"job_id": str(job_id)})
        finally:
            hb_stop.set()
            hb.join(timeout=2)
        self._finish(job_id, ctx, status, error)

    def _finish(self, job_id, ctx: JobContext, status: JobStatus, error: str | None) -> None:
        with SessionLocal() as db:
            job = db.get(Job, job_id)
            if job is None:
                return
            job.total_items = max(ctx.total, ctx.processed)
            job.processed_items, job.succeeded_items = ctx.processed, ctx.succeeded
            job.failed_items, job.skipped_items = ctx.failed, ctx.skipped
            job.result = dict(ctx.result)
            for line in ctx._pending_log:
                append_log(job, line)
            if status == JobStatus.FAILED and job.attempts < job.max_attempts and not job.cancel_requested:
                # Automatic retry; handlers are idempotent so this resumes, not restarts.
                job.status = JobStatus.QUEUED
                append_log(job, f"attempt {job.attempts} failed; re-queued")
            else:
                job.status = status
                job.finished_at = utcnow()
            job.error = error
            db.commit()
            log.info("job finished", extra={"job_id": str(job_id), "status": job.status.value})

    def _heartbeat_loop(self, job_id, stop: threading.Event) -> None:
        while not stop.wait(self.settings.worker_heartbeat_seconds):
            try:
                with SessionLocal() as db:
                    heartbeat(db, job_id)
            except Exception:  # noqa: BLE001
                log.exception("heartbeat failed")
