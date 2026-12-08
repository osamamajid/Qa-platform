"""Vercel entrypoint: the FastAPI backend as one Python function (all /api/* routes rewrite here)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("SERVERLESS", "1")
os.environ.setdefault("AUTO_MIGRATE", "1")
os.environ.setdefault("SEED_DEMO_DATA", "1")
os.environ.setdefault("MODEL_DIR", str(ROOT / "models" / "bundles"))
os.environ.setdefault("REDIS_URL", "")
os.environ.setdefault("FAISS_OPT_LEVEL", "generic")    # skip probing AVX variants on cold start
os.environ.setdefault("ENVIRONMENT", "production")   # secure cookies; JWT secret generated and kept in the DB

from app.main import create_app  # noqa: E402

app = create_app()
