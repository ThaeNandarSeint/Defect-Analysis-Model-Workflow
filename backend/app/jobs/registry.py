from collections.abc import Callable

from sqlalchemy.orm import Session

from app.jobs.context import JobContext

HandlerFn = Callable[[JobContext, Session], None]
HANDLERS: dict[str, HandlerFn] = {}


def handler(job_type: str) -> Callable[[HandlerFn], HandlerFn]:
    def deco(fn: HandlerFn) -> HandlerFn:
        HANDLERS[job_type] = fn
        return fn
    return deco


def load_handlers() -> None:
    # Import for side-effect registration.
    from app.jobs.handlers import annotation, dataset_build, evaluation, frame_extraction, training, zip_ingest  # noqa: F401
