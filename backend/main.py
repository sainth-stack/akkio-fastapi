"""
Akkio FastAPI — Multi-Agent, App Builder, auth, and health checks.
"""
import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("akkio")

from db import MongoDatabase
from db.init_db import init_schemas, shutdown_db
from api.cors_config import build_cors_middleware_kwargs

db = MongoDatabase()


DB_INIT_RETRY_SECONDS = int(os.getenv("DB_INIT_RETRY_SECONDS", "30"))


def _init_schemas_until_ready(stop: threading.Event) -> None:
    """Keep retrying index/schema setup; an unreachable Atlas must not crash-loop the server."""
    from db.mongodb import MONGODB_DB_NAME

    attempt = 0
    while not stop.is_set():
        attempt += 1
        try:
            init_schemas()
            logger.info("Database backend: MongoDB (db=%s) ready after %d attempt(s)", MONGODB_DB_NAME, attempt)
            return
        except Exception as exc:
            logger.error(
                "Database initialization failed (attempt %d), retrying in %ds. "
                "If this is a timeout, add this server's public IP to MongoDB Atlas → Network Access. Error: %s",
                attempt,
                DB_INIT_RETRY_SECONDS,
                str(exc)[:300],
            )
        stop.wait(DB_INIT_RETRY_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    stop = threading.Event()
    threading.Thread(target=_init_schemas_until_ready, args=(stop,), name="db-init", daemon=True).start()
    yield
    stop.set()
    shutdown_db()


app = FastAPI(title="Akkio", version="2", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Return JSON instead of plain 'Internal Server Error' HTML."""
    from fastapi import HTTPException

    if isinstance(exc, HTTPException):
        detail = exc.detail
        if not isinstance(detail, (str, dict, list)):
            detail = str(detail)
        return JSONResponse(status_code=exc.status_code, content={"detail": detail})
    from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError

    if isinstance(exc, (ConnectionFailure, ServerSelectionTimeoutError)):
        logger.error("Database unreachable on %s %s: %s", request.method, request.url.path, str(exc)[:300])
        return JSONResponse(
            status_code=503,
            content={"detail": "Database is unreachable right now. Please try again in a minute."},
        )
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected server error occurred. Please try again.",
            "error": str(exc)[:500],
            "path": request.url.path,
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


# Compress large Vite bundles (/app/.../assets/*.js can be multi‑MB without this).
app.add_middleware(GZipMiddleware, minimum_size=860)
app.add_middleware(CORSMiddleware, **build_cors_middleware_kwargs())

from api.akkio.main import akkio_router

app.include_router(akkio_router, prefix="/api")

from api.auth.router import router as auth_router
from api.admin.router import router as admin_router

app.include_router(auth_router, prefix="/api/auth")
app.include_router(admin_router, prefix="/api/admin")

from api.app_creator.dynamic_app_router import router as dynamic_app_router
from api.app_creator.static_app_router import router as static_app_router
from api.app_creator.spec_preview_router import router as spec_preview_router
from api.app_creator.app_creator import router as app_builder_router
from api.app_creator.apps_api import router as app_builder_apps_router
from api.app_creator.agent_api import router as agent_router
from api.app_creator.codegen_api import router as codegen_router
from api.app_creator.planning_api import router as planning_router
from api.app_creator.deployment_api import router as deployment_router
from api.app_creator.github_api import router as github_router
from api.app_creator.test_api import router as test_router

app.include_router(dynamic_app_router)
app.include_router(static_app_router)
app.include_router(spec_preview_router)
app.include_router(app_builder_router)
app.include_router(app_builder_apps_router, prefix="/api/app-builder")
app.include_router(agent_router)
app.include_router(codegen_router)
app.include_router(planning_router)
app.include_router(deployment_router)
app.include_router(github_router)
app.include_router(test_router)


@app.get("/api/health")
async def health_check():
    health_status = {
        "api": "healthy",
        "timestamp": datetime.now().isoformat(),
        "database": {},
    }
    try:
        pool_status = MongoDatabase.get_pool_status()
        health_status["database"] = pool_status
        db.ensure_connection()
        health_status["database"]["connectivity"] = "connected"
    except Exception as e:
        health_status["database"] = {"status": "error", "error": str(e)}
        health_status["api"] = "degraded"
    status_code = 200 if health_status["api"] == "healthy" else 503
    return JSONResponse(content=health_status, status_code=status_code)


if __name__ == "__main__":
    import uvicorn

    from app_builder.services.runtime_paths import get_runtime_root

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    _runtime_root = os.path.abspath(get_runtime_root())
    os.makedirs(_runtime_root, exist_ok=True)
    _reload_dirs = [
        os.path.join(os.path.dirname(__file__), "api"),
        os.path.join(os.path.dirname(__file__), "db"),
        os.path.join(os.path.dirname(__file__), "app_builder", "agents"),
        os.path.join(os.path.dirname(__file__), "app_builder", "services"),
        os.path.join(os.path.dirname(__file__), "app_builder", "graph"),
        os.path.join(os.path.dirname(__file__), "app_builder", "schemas"),
    ]
    _reload_dirs = [d for d in _reload_dirs if os.path.isdir(d)]
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True,
        reload_dirs=_reload_dirs,
        reload_includes=["*.py"],
    )
