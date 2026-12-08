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


def test_root_requirements_match_backend_requirements():
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    pins = lambda p: sorted(l.split("#")[0].strip() for l in p.read_text().splitlines()  # noqa: E731
                            if l.split("#")[0].strip() and not l.startswith("-r"))
    assert pins(root / "requirements.txt") == pins(root / "backend" / "requirements.txt")


def test_vercel_function_includes_runtime_files():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    cfg = json.loads((root / "vercel.json").read_text())
    inc = cfg["functions"]["api/index.py"]["includeFiles"]
    meta = json.loads((root / "models/bundles/20261207-115536-onnx-int8/meta.json").read_text())
    for need in ("backend/app/", "backend/ai_engine/", "backend/alembic/", "data/raw/demo_topics.json",
                 "models/bundles/20261207-115536-onnx-int8/"):
        assert need.rstrip("/") in inc
    assert (root / "models/bundles/20261207-115536-onnx-int8" / meta["encoder_file"]).exists()
