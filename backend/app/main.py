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
    if settings.environment == "production":
        if len(settings.jwt_secret) < 32 or settings.jwt_secret == "change-me":
            raise RuntimeError("JWT_SECRET must be set to a random value of at least 32 characters in production")
        if not settings.cookie_secure:
            raise RuntimeError("COOKIE_SECURE must be true in production (serve over HTTPS)")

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
    @app.middleware("http")
    async def security_headers(request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return resp

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PUT", "DELETE"],
                       allow_headers=["Content-Type", "X-CSRF-Token"])
    install_error_handlers(app)
    _include_routers(app)
    return app


def _include_routers(app: FastAPI) -> None:
    from app.api.v1 import admin, auth, community, health, questions, search
    for r in (health, auth, questions, community, search, admin):
        app.include_router(r.router, prefix="/api/v1")


def _startup_hook(app: FastAPI) -> None:
    from app.services.search_service import SearchService
    app.state.search = SearchService(app.state.SessionLocal, app.state.redis, app.state.settings)
    try:
        app.state.search.load_active()
    except Exception:
        logging.getLogger("app").exception("search model failed to load; search returns 503 until fixed")


app = None if __name__ == "__main__" else create_app()  # uvicorn app.main:app
