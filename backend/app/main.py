import logging
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import Settings
from app.core.errors import install_error_handlers
from app.database.session import make_sessionmaker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.SessionLocal = make_sessionmaker(settings.database_url)
        app.state.redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        _startup_hook(app)
        yield
        app.state.SessionLocal.kw["bind"].dispose()

    app = FastAPI(title="QA Hybrid Search API", version="1.0.0", lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PUT", "DELETE"],
                       allow_headers=["Content-Type", "X-CSRF-Token"])
    install_error_handlers(app)
    _include_routers(app)
    return app


def _include_routers(app: FastAPI) -> None:
    from app.api.v1 import health
    app.include_router(health.router, prefix="/api/v1")


def _startup_hook(app: FastAPI) -> None:
    pass


app = None
if __name__ != "__main__":  # uvicorn app.main:app
    try:
        app = create_app()
    except Exception:  # settings missing at import time in tests
        app = None
