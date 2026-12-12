"""FastAPI application factory and entry point."""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.agent.runner import drain_background_writes
from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.memories import router as memories_router
from app.api.runs import router as runs_router
from app.api.tools import router as tools_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.reaper import run_reaper
from app.core.security import require_access
from app.core.static import CachedStaticFiles
from app.db.models import EMBEDDING_DIM
from app.db.session import SessionLocal, engine
from app.llm.base import LLMError
from app.memory.extraction import drain_pending_extractions
from app.rag.embeddings import check_dimension, get_embedder
from app.sql.executor import dispose_readonly_engines


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Startup: load the embedding model, verify its dimension, start the reaper.

    Shutdown: stop the reaper, finish background writes, close the pools.
    """
    settings = get_settings()
    if settings.embedding_dim != EMBEDDING_DIM:
        raise RuntimeError(
            f"EMBEDDING_DIM={settings.embedding_dim} but the schema uses vector({EMBEDDING_DIM})."
        )
    await check_dimension(get_embedder(), settings.embedding_dim)
    reaper = (
        asyncio.create_task(run_reaper(SessionLocal, settings))
        if settings.reaper_interval_s > 0
        else None
    )
    yield
    if reaper is not None:
        reaper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reaper
    await drain_background_writes()
    await drain_pending_extractions()
    await dispose_readonly_engines()
    if settings.sql_backend == "snowflake":
        from app.sql.snowflake import close_snowflake_backends

        await close_snowflake_backends()
    await engine.dispose()


def create_app() -> FastAPI:
    """Build the FastAPI app. A factory keeps tests free to build fresh instances."""
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=f"{settings.app_name} API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Open: health checks (used by the platform) and the login itself.
    app.include_router(health_router, prefix="/api")
    app.include_router(auth_router, prefix="/api")
    # Everything else needs the demo token when DEMO_PASSWORD is set.
    protected = [Depends(require_access)]
    for router in (chat_router, tools_router, runs_router, documents_router, memories_router):
        app.include_router(router, prefix="/api", dependencies=protected)

    @app.exception_handler(LLMError)
    async def llm_error_handler(_request: Request, exc: LLMError) -> JSONResponse:
        # E.g. a missing API key while building the provider, before any streaming starts.
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)}
        )

    # Production image: the built frontend is served by the API itself (one origin,
    # one container). Mounted last so /api routes take precedence.
    if settings.static_dir and Path(settings.static_dir).is_dir():
        app.mount("/", CachedStaticFiles(directory=settings.static_dir, html=True), name="frontend")

    return app


app = create_app()
