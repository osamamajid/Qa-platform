"""Serverless (Vercel) mode: no lifespan events, no Redis, platform-provided DB URLs, auto migrate + seed."""
import threading
import time
import uuid

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from tests.conftest import PG_ADMIN


# ---------------------------------------------------------------- in-memory Redis stand-in
def test_memory_redis_covers_used_commands():
    from app.core.memory_redis import MemoryRedis
    r = MemoryRedis()
    assert r.ping() and r.get("x") is None
    assert r.incr("n") == 1 and r.incr("n") == 2
    r.setex("t", 1, "v"); assert r.get("t") == "v" and r.exists("t") == 1
    r.set("k", "a"); r.delete("k"); assert r.get("k") is None
    r.hset("h", "a", "1"); r.hset("h", "b", "2")
    assert sorted(r.hkeys("h")) == ["a", "b"] and r.hget("h", "a") == "1" and sorted(r.hvals("h")) == ["1", "2"]
    r.hdel("h", "a"); assert r.hkeys("h") == ["b"]
    r.set("e", "1"); r.expire("e", 0.05); time.sleep(0.1); assert r.get("e") is None


# ---------------------------------------------------------------- platform DB URLs
def test_database_url_from_platform_variables(monkeypatch):
    from app.core.config import Settings
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_URL", "postgres://u:p@pooler.host:6543/db?sslmode=require&supa=base-pooler.x&pgbouncer=true")
    s = Settings(_env_file=None)
    assert s.database_url == "postgresql+psycopg://u:p@pooler.host:6543/db?sslmode=require"


def test_empty_redis_url_means_in_memory(monkeypatch):
    from app.core.config import Settings
    assert Settings(_env_file=None, redis_url="").redis_url == ""


# ---------------------------------------------------------------- serverless app on a fresh database
@pytest.fixture()
def fresh_db_url():
    name = f"qa_sls_{uuid.uuid4().hex[:8]}"
    admin = sa.create_engine(PG_ADMIN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(sa.text(f'CREATE DATABASE "{name}"'))
    url = PG_ADMIN.rsplit("/", 1)[0] + "/" + name
    yield url
    with admin.connect() as c:
        c.execute(sa.text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


def _settings(url, model_dir):
    from app.core.config import Settings
    return Settings(_env_file=None, database_url=url, redis_url="", serverless=True, auto_migrate=True,
                    seed_demo_data=True, jwt_secret="s" * 40, cookie_secure=False, model_dir=str(model_dir))


def test_serverless_app_works_without_lifespan_or_redis(fresh_db_url, settings):
    from app.main import create_app
    app = create_app(_settings(fresh_db_url, settings.model_dir))
    c = TestClient(app)                      # NOT used as a context manager → no lifespan events
    h = c.get("/api/v1/health").json()
    assert h["status"] == "ok" and h["indexed_questions"] >= 128
    r = c.post("/api/v1/search", json={"query": "كيف احمي السيرفر من DDoS", "top_k": 3})
    assert r.status_code == 200 and r.json()["results"]
    eng = app.state.SessionLocal.kw["bind"]
    assert type(eng.pool).__name__ == "NullPool"          # no idle connections held by frozen instances


def test_concurrent_cold_starts_migrate_and_seed_once(fresh_db_url, settings):
    from app.main import create_app
    errors = []

    def boot():
        try:
            create_app(_settings(fresh_db_url, settings.model_dir))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)
    ts = [threading.Thread(target=boot) for _ in range(3)]
    [t.start() for t in ts]; [t.join(120) for t in ts]
    assert not errors, errors
    with sa.create_engine(fresh_db_url.replace("postgresql+psycopg", "postgresql+psycopg")).connect() as c:
        assert c.scalar(sa.text("SELECT count(*) FROM questions")) == _demo_question_count()


def _demo_question_count() -> int:
    from ai_engine.data import clean, load_dataset
    from scripts.seed_demo import DEMO
    return len(clean(load_dataset(DEMO))[0])


def test_vercel_entrypoint_exposes_asgi_app(monkeypatch, fresh_db_url, settings):
    import importlib
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    for k, v in {"DATABASE_URL": fresh_db_url, "REDIS_URL": "", "SERVERLESS": "1", "AUTO_MIGRATE": "1",
                 "SEED_DEMO_DATA": "1", "JWT_SECRET": "s" * 40, "COOKIE_SECURE": "true",
                 "MODEL_DIR": str(settings.model_dir), "ENVIRONMENT": "production",
                 "FAISS_OPT_LEVEL": "generic"}.items():   # every key api/index.py sets → restored after the test
        monkeypatch.setenv(k, v)
    monkeypatch.syspath_prepend(str(root))
    sys.modules.pop("api.index", None)
    mod = importlib.import_module("api.index")
    assert TestClient(mod.app, base_url="https://testserver").get("/api/v1/health").status_code == 200


def test_jwt_secret_generated_once_and_shared_via_database(fresh_db_url, settings):
    from app.core.config import Settings
    from app.main import create_app
    mk = lambda: Settings(_env_file=None, database_url=fresh_db_url, redis_url="", serverless=True,  # noqa: E731
                          auto_migrate=True, environment="production", cookie_secure=True,
                          jwt_secret="", model_dir=str(settings.model_dir))
    a, b = create_app(mk()), create_app(mk())          # two cold-started instances
    sa_, sb = a.state.settings.jwt_secret, b.state.settings.jwt_secret
    assert len(sa_) >= 43 and sa_ == sb
    # a login token issued by one instance is accepted by the other
    TestClient(a).post("/api/v1/auth/register", json={"username": "shared1", "email": "s1@example.com", "password": "Str0ngPass!"})
    tok = TestClient(a, base_url="https://t").post("/api/v1/auth/login", json={"username": "shared1", "password": "Str0ngPass!"}).json()["access_token"]
    assert TestClient(b).get("/api/v1/users/me", headers={"Authorization": f"Bearer {tok}"}).status_code == 200


def test_production_without_secret_and_without_database_storage_still_refuses():
    from app.core.config import Settings
    from app.main import create_app
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        create_app(Settings(_env_file=None, environment="production", jwt_secret="", cookie_secure=True))


def test_serverless_production_still_requires_secure_cookies(fresh_db_url, settings):
    from app.core.config import Settings
    from app.main import create_app
    with pytest.raises(RuntimeError, match="COOKIE_SECURE"):
        create_app(Settings(_env_file=None, database_url=fresh_db_url, redis_url="", serverless=True, auto_migrate=True,
                            environment="production", cookie_secure=False, jwt_secret="", model_dir=str(settings.model_dir)))
