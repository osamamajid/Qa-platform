from typing import Annotated

import os
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from environment variables (see .env.example)."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "development"
    database_url: str = "postgresql+psycopg://postgres@localhost:5433/qa"
    redis_url: str = "redis://localhost:6380/0"
    jwt_secret: str = "change-me"
    jwt_expire_minutes: int = 60 * 12
    cookie_secure: bool = True
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]
    model_dir: str = "../models"
    candidate_limit: int = 50
    search_cache_seconds: int = 300
    search_rate_limit_per_minute: int = 30
    lookup_rate_limit_per_minute: int = 120   # related-questions / duplicate-check lookups
    write_rate_limit_per_minute: int = 60
    siamese_backend: str = "hashing"          # hashing | sbert
    sbert_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    smtp_from: str = "no-reply@example.com"
    public_url: str = "http://localhost:5173"
    login_max_failures: int = 5          # per account per 15 minutes
    seed_demo_data: bool = False
    serverless: bool = False      # Vercel/Lambda: no lifespan events, no idle DB pool, optional Redis
    auto_migrate: bool = False    # run Alembic migrations (and the demo seed if enabled) at startup
    frontend_dist: str | None = None  # serve the built React app from this folder (single-service deploys)

    @model_validator(mode="before")
    @classmethod
    def _platform_database_url(cls, data):
        """Vercel's Neon/Supabase integrations provide POSTGRES_URL instead of DATABASE_URL."""
        if isinstance(data, dict) and not data.get("database_url") and not os.environ.get("DATABASE_URL"):
            for name in ("POSTGRES_URL", "POSTGRES_PRISMA_URL", "DATABASE_URL_UNPOOLED"):
                if os.environ.get(name):
                    data = {**data, "database_url": os.environ[name]}
                    break
        return data

    @field_validator("database_url")
    @classmethod
    def _psycopg3(cls, v: str) -> str:
        """Hosting platforms give postgres:// URLs; use the psycopg 3 driver and drop query
        parameters libpq does not understand (e.g. Supabase's supa=…, pgbouncer=true)."""
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                v = "postgresql+psycopg://" + v[len(prefix):]
                break
        parts = urlsplit(v)
        keep = {"sslmode", "sslrootcert", "sslcert", "sslkey", "connect_timeout", "application_name",
                "options", "target_session_attrs", "channel_binding", "gssencmode"}
        q = [(k, val) for k, val in parse_qsl(parts.query) if k in keep]
        return urlunsplit(parts._replace(query=urlencode(q)))

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _origins(cls, v):
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("["):
                import json
                return json.loads(v)
            return [o.strip() for o in v.split(",") if o.strip()]
        return v
