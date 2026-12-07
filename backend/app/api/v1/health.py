from fastapi import APIRouter, Request
from sqlalchemy import text

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request):
    st = request.app.state
    db = redis_ok = "ok"
    try:
        with st.SessionLocal() as s:
            s.execute(text("SELECT 1"))
    except Exception:
        db = "down"
    try:
        st.redis.ping()
    except Exception:
        redis_ok = "down"
    search = getattr(st, "search", None)
    ready = bool(search and search.pipeline)
    return {"status": "ok" if db == "ok" and ready else "degraded", "db": db, "redis": redis_ok,
            "model_version": search.model_version if search else None,
            "indexed_questions": search.indexed_count if search else 0}
