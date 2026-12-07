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
