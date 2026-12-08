from typing import Annotated

from pydantic import field_validator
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

    @field_validator("database_url")
    @classmethod
    def _psycopg3(cls, v: str) -> str:
        """Hosting platforms (Render, Heroku, Supabase) give postgres:// URLs; use the psycopg 3 driver."""
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                return "postgresql+psycopg://" + v[len(prefix):]
        return v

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
