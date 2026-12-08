import pytest

from app.core.config import Settings
from app.main import create_app


@pytest.mark.parametrize("secret", ["change-me", "short", ""])
def test_production_refuses_weak_jwt_secret(secret):
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        create_app(Settings(environment="production", jwt_secret=secret))


def test_production_requires_secure_cookies():
    with pytest.raises(RuntimeError, match="COOKIE_SECURE"):
        create_app(Settings(environment="production", jwt_secret="x" * 64, cookie_secure=False))


@pytest.mark.parametrize("url", ["postgres://u:p@h:5432/db", "postgresql://u:p@h:5432/db"])
def test_platform_database_urls_use_psycopg3(url):
    assert Settings(database_url=url).database_url == "postgresql+psycopg://u:p@h:5432/db"


def test_cors_origins_accepts_comma_list():
    assert Settings(cors_origins="https://a.netlify.app, http://localhost:5173").cors_origins == \
        ["https://a.netlify.app", "http://localhost:5173"]
