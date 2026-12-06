import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.routers import annotations, dataset_versions, jobs, media, models, projects, system, training
from app.services.errors import ServiceError

log = logging.getLogger("cvf.api")


def create_app() -> FastAPI:
    s = get_settings()
    configure_logging(s.log_level, s.log_json)
    app = FastAPI(title="CV Model Factory", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    for r in (system.router, projects.router, media.router, jobs.router, annotations.router, dataset_versions.router, training.router, models.router):
        app.include_router(r, prefix="/api/v1")
    return app


app = create_app()
