from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from environment variables (see .env.example)."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "development"
    database_url: str = "postgresql+psycopg://postgres@localhost:5433/qa"
    redis_url: str = "redis://localhost:6380/0"
    jwt_secret: str = "change-me"
    jwt_expire_minutes: int = 60 * 12
    cookie_secure: bool = True
    cors_origins: list[str] = ["http://localhost:5173"]
    model_dir: str = "../models"
    candidate_limit: int = 50
    search_cache_seconds: int = 300
    search_rate_limit_per_minute: int = 30
    write_rate_limit_per_minute: int = 60
    siamese_backend: str = "hashing"          # hashing | sbert
    sbert_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    smtp_host: str | None = None
    seed_demo_data: bool = False
