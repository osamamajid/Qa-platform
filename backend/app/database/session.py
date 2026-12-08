from collections.abc import Iterator

from fastapi import Request
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker


def make_sessionmaker(url: str, serverless: bool = False) -> sessionmaker:
    if serverless:
        # frozen/short-lived instances must not hold idle connections; transaction poolers
        # (pgbouncer, Supabase/Neon poolers) do not support server-side prepared statements
        from sqlalchemy.pool import NullPool
        engine = create_engine(url, poolclass=NullPool, connect_args={"prepare_threshold": None})
    else:
        engine = create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=10)
    return sessionmaker(engine, expire_on_commit=False)


def get_db(request: Request) -> Iterator[Session]:
    db = request.app.state.SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
