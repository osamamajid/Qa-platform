"""Test fixtures: a real PostgreSQL database (fresh per session) and a real Redis."""
import os
import subprocess
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa

ROOT = Path(__file__).resolve().parents[1]
PG_ADMIN = os.environ.get("TEST_PG_ADMIN_URL", "postgresql+psycopg://postgres@localhost:5433/postgres")
REDIS_URL = os.environ.get("TEST_REDIS_URL", "redis://localhost:6380/15")


@pytest.fixture(scope="session")
def db_url():
    if "TEST_PG_ADMIN_URL" not in os.environ:
        subprocess.run(["bash", str(ROOT / "scripts/dev_services.sh"), "start"], check=True,
                       capture_output=True)
    name = f"qa_test_{uuid.uuid4().hex[:8]}"
    admin = sa.create_engine(PG_ADMIN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(sa.text(f'CREATE DATABASE "{name}"'))
    url = PG_ADMIN.rsplit("/", 1)[0] + "/" + name
    yield url
    sa.create_engine(url).dispose()
    with admin.connect() as c:
        c.execute(sa.text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


@pytest.fixture(scope="session")
def migrated_db(db_url):
    from alembic import command
    from alembic.config import Config
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    return db_url


@pytest.fixture(scope="session")
def settings(migrated_db, tmp_path_factory):
    from app.core.config import Settings
    from scripts.train import train_bundle
    model_dir = tmp_path_factory.mktemp("models")
    train_bundle(str(ROOT.parent / "data/raw/demo_topics.json"), str(model_dir), log=lambda *_: None)
    return Settings(database_url=migrated_db, redis_url=REDIS_URL, jwt_secret="test-secret-" + "x" * 32,
                    model_dir=str(model_dir), environment="test",
                    search_rate_limit_per_minute=30, cookie_secure=False)


@pytest.fixture(scope="session")
def app(settings):
    from app.main import create_app
    return create_app(settings)


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient
    import redis
    redis.Redis.from_url(REDIS_URL).flushdb()
    with TestClient(app) as c:
        yield c
