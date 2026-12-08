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
    db_secret = settings.auto_migrate and _weak_secret(settings.jwt_secret)
    if db_secret:
        settings.jwt_secret = ""   # generated (once) and stored in the database during startup
    else:
        _check_production(settings)
    if settings.environment == "production" and not settings.cookie_secure:
        raise RuntimeError("COOKIE_SECURE must be true in production (serve over HTTPS)")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not settings.serverless:          # serverless instances initialise at import time instead
            _init_state(app, settings)
            if db_secret:
                _check_production(settings)
        yield
        if not settings.serverless:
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
    if settings.frontend_dist:
        _mount_frontend(app, settings.frontend_dist)
    if settings.serverless:
        _init_state(app, settings)
        if db_secret:
            _check_production(settings)   # the stored secret must now be loaded
    return app


def _mount_frontend(app: FastAPI, dist: str) -> None:
    """Serve the React build: hashed assets with long caching, every other non-API path → index.html."""
    from pathlib import Path

    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    root = Path(dist).resolve()
    index = root / "index.html"

    class CachedStatic(StaticFiles):
        async def get_response(self, path, scope):
            resp = await super().get_response(path, scope)
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
            return resp

    if (root / "assets").is_dir():
        app.mount("/assets", CachedStatic(directory=root / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str):
        if path.startswith("api/"):
            from app.core.errors import AppError
            raise AppError("not_found", "Not Found", 404)
        f = (root / path).resolve()
        if path and f.is_file() and root in f.parents:   # favicon etc.; never outside dist
            return FileResponse(f)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


def _check_production(settings: Settings) -> None:
    if settings.environment != "production":
        return
    if _weak_secret(settings.jwt_secret):
        raise RuntimeError("JWT_SECRET must be set to a random value of at least 32 characters in production")
    if not settings.cookie_secure:
        raise RuntimeError("COOKIE_SECURE must be true in production (serve over HTTPS)")


def _weak_secret(secret: str) -> bool:
    return len(secret or "") < 32 or secret == "change-me"


def _init_state(app: FastAPI, settings: Settings) -> None:
    app.state.settings = settings
    app.state.SessionLocal = make_sessionmaker(settings.database_url, serverless=settings.serverless)
    if settings.redis_url:
        app.state.redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    else:
        from app.core.memory_redis import MemoryRedis
        app.state.redis = MemoryRedis()
    if settings.auto_migrate:
        _migrate_and_seed(settings)
    _startup_hook(app)


MIGRATION_LOCK = 7_412_390  # pg_advisory_lock key: one instance migrates/seeds, the others wait


def _migrate_and_seed(settings: Settings) -> None:
    from pathlib import Path

    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import NullPool
    root = Path(__file__).resolve().parents[1]
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", settings.database_url.replace("%", "%%"))
    eng = create_engine(settings.database_url, poolclass=NullPool, connect_args={"prepare_threshold": None})
    with eng.connect() as lock:
        lock.execute(text("SELECT pg_advisory_lock(:k)"), {"k": MIGRATION_LOCK})
        try:
            command.upgrade(cfg, "head")
            if not settings.jwt_secret:
                settings.jwt_secret = _shared_secret(eng, "jwt_secret")
            if settings.seed_demo_data:
                import sys
                sys.path.insert(0, str(root))
                from scripts.seed_demo import seed
                with Session(eng) as s:
                    n = seed(s)
                    s.commit()
                logging.getLogger("app").info("demo seed: %d new questions", n)
        finally:
            lock.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": MIGRATION_LOCK})
            lock.commit()
    eng.dispose()


def _shared_secret(eng, key: str) -> str:
    """Read the secret, creating a random one on first boot (caller holds the migration lock)."""
    import secrets

    from sqlalchemy import text
    with eng.begin() as c:
        v = c.scalar(text("SELECT value FROM app_secrets WHERE key = :k"), {"k": key})
        if not v:
            v = secrets.token_urlsafe(48)
            c.execute(text("INSERT INTO app_secrets (key, value) VALUES (:k, :v)"), {"k": key, "v": v})
            logging.getLogger("app").warning("generated and stored a new %s (no env value set)", key)
        return v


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


_app = None


def __getattr__(name):  # `uvicorn app.main:app` builds the app on first access, not at import
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
