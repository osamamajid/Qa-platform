"""Administration: dashboard, analytics, model registry, evaluation, activation, moderation, datasets."""
import logging
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from sqlalchemy import case, cast, Date, func, select
from sqlalchemy.orm import Session

from app.api.deps import require_role
from app.core.errors import AppError
from app.database.session import get_db
from app.models import (Answer, AuditLog, Category, ModelRegistry, ModelStatus, Question, RelevanceJudgment, Report,
                        Role, SearchQuery, SearchResult, Tag, User)
from app.schemas import CategoryIn, CategoryOut, UserOut

router = APIRouter(prefix="/admin", tags=["admin"])
admin_only = require_role(Role.admin)
staff = require_role(Role.admin, Role.moderator)
log = logging.getLogger("admin")


def _since(days):
    return datetime.now(timezone.utc) - timedelta(days=days)


@router.get("/dashboard")
def dashboard(request: Request, db: Session = Depends(get_db), _: User = Depends(staff)):
    c = lambda m: db.scalar(select(func.count()).select_from(m))  # noqa: E731
    searches = c(SearchQuery)
    with_feedback = db.scalar(select(func.count(func.distinct(RelevanceJudgment.query_id))))
    helpful = db.scalar(select(func.count(func.distinct(RelevanceJudgment.query_id))).where(RelevanceJudgment.relevance_grade >= 2))
    vol = db.execute(select(cast(SearchQuery.created_at, Date), func.count(), func.avg(SearchQuery.latency_ms))
                     .where(SearchQuery.created_at >= _since(30)).group_by(cast(SearchQuery.created_at, Date))
                     .order_by(cast(SearchQuery.created_at, Date))).all()
    top_q = db.execute(select(SearchQuery.query_text, func.count().label("n")).group_by(SearchQuery.query_text)
                       .order_by(func.count().desc()).limit(10)).all()
    most_returned = db.execute(select(Question.id, Question.title, func.count().label("n"))
                               .join(SearchResult, SearchResult.question_id == Question.id)
                               .where(SearchResult.ranking_position <= 3).group_by(Question.id)
                               .order_by(func.count().desc()).limit(10)).all()
    active = db.scalar(select(ModelRegistry).where(ModelRegistry.status == ModelStatus.active))
    svc = request.app.state.search
    lat = db.execute(select(func.avg(SearchQuery.latency_ms),
                            func.percentile_cont(0.95).within_group(SearchQuery.latency_ms))).one()
    return {
        "totals": {"users": c(User), "questions": c(Question), "answers": c(Answer), "searches": searches,
                   "open_reports": db.scalar(select(func.count()).where(Report.status == "open"))},
        "search_volume": [{"date": d.isoformat(), "count": n, "avg_latency_ms": round(l or 0, 1)} for d, n, l in vol],
        "search_success": {"searches_with_feedback": with_feedback, "searches_marked_helpful": helpful,
                           "rate": round(helpful / with_feedback, 3) if with_feedback else None,
                           "definition": "share of searches with feedback where a result was marked helpful"},
        "top_queries": [{"query": q, "count": n} for q, n in top_q],
        "most_returned_questions": [{"id": i, "title": t, "count": n} for i, t, n in most_returned],
        "latency_ms": {"mean": round(lat[0] or 0, 1), "p95": round(lat[1] or 0, 1)},
        "active_model": {"version": active.model_version if active else None,
                         "metrics": active.evaluation_metrics if active else None},
        "index": {"questions_indexed": svc.indexed_count, "generation": svc.generation},
    }


@router.get("/analytics")
def analytics(db: Session = Depends(get_db), _: User = Depends(staff), days: int = Query(30, ge=1, le=365)):
    by_lang = db.execute(select(SearchQuery.language, func.count()).where(SearchQuery.created_at >= _since(days))
                         .group_by(SearchQuery.language)).all()
    rank_dist = db.execute(select(SearchResult.ranking_position, func.count())
                           .join(RelevanceJudgment, (RelevanceJudgment.query_id == SearchResult.query_id) &
                                 (RelevanceJudgment.candidate_question_id == SearchResult.question_id))
                           .where(RelevanceJudgment.relevance_grade >= 2)
                           .group_by(SearchResult.ranking_position).order_by(SearchResult.ranking_position)).all()
    zero = db.scalar(select(func.count()).where(SearchQuery.total_candidates == 0, SearchQuery.created_at >= _since(days)))
    return {"queries_by_language": dict(by_lang),
            "helpful_results_by_rank": [{"rank": r, "count": n} for r, n in rank_dist],
            "zero_result_searches": zero,
            "questions_by_category": [{"category": n or "—", "count": k} for n, k in db.execute(
                select(Category.name, func.count(Question.id)).select_from(Question)
                .outerjoin(Category, Category.id == Question.category_id).group_by(Category.name))]}


@router.get("/search-logs")
def search_logs(db: Session = Depends(get_db), _: User = Depends(staff), page: int = Query(1, ge=1),
                page_size: int = Query(50, ge=1, le=200)):
    total = db.scalar(select(func.count()).select_from(SearchQuery))
    rows = db.scalars(select(SearchQuery).order_by(SearchQuery.id.desc()).offset((page - 1) * page_size).limit(page_size))
    return {"items": [{"id": r.id, "query": r.query_text, "language": r.language, "model_version": r.model_version,
                       "candidates": r.total_candidates, "latency_ms": r.latency_ms,
                       "created_at": r.created_at.isoformat()} for r in rows],
            "total": total, "page": page, "page_size": page_size}


# ------------------------------------------------------------------ models
def _model_out(m: ModelRegistry):
    return {"id": m.id, "model_name": m.model_name, "model_version": m.model_version, "model_type": m.model_type,
            "model_path": m.model_path, "status": m.status.value, "evaluation_metrics": m.evaluation_metrics,
            "created_at": m.created_at.isoformat()}


@router.get("/models")
def models(request: Request, db: Session = Depends(get_db), user: User = Depends(staff)):
    request.app.state.search.sync_registry(db)
    return [_model_out(m) | ({} if user.role == Role.admin else {"model_path": None}) for m in db.scalars(select(ModelRegistry).order_by(ModelRegistry.created_at.desc()))]


def _get_model(db, mid) -> ModelRegistry:
    m = db.get(ModelRegistry, mid)
    if not m:
        raise AppError("not_found", "Model not found", 404)
    return m


@router.post("/models/{mid}/evaluate", status_code=202)
def evaluate_model(mid: int, request: Request, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    m = _get_model(db, mid)
    svc, SessionLocal = request.app.state.search, request.app.state.SessionLocal

    def job():  # runs off the request thread; live search keeps using the active model
        try:
            res = svc.evaluate(m)
            with SessionLocal() as s:
                mm = s.get(ModelRegistry, mid)
                mm.evaluation_metrics = {**(mm.evaluation_metrics or {}), **res}
                s.add(AuditLog(user_id=user.id, action="model.evaluate", target=mm.model_version))
                s.commit()
        except Exception:
            log.exception("evaluation failed for model %s", mid)
    threading.Thread(target=job, daemon=True).start()
    return {"status": "started", "model_id": mid}


@router.post("/models/{mid}/activate")
def activate_model(mid: int, request: Request, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    m = _get_model(db, mid)
    request.app.state.search.activate(db, m, user.id)
    return _model_out(m)


@router.post("/models/train", status_code=202)
def train_model(request: Request, user: User = Depends(admin_only)):
    """Train a new CANDIDATE bundle from the questions in the database (never auto-activated)."""
    st = request.app.state

    def job():
        try:
            from ai_engine.data import Row
            from scripts.train import train_rows
            with st.SessionLocal() as s:
                qs = st.search._load_questions(s)
            rows = [Row(str(q.id), q.title, q.body, q.answer_text, q.category, q.language, q.tags, q.group or f"q{q.id}")
                    for q in qs]
            p, holdout = train_rows(rows)
            p.save(Path(st.settings.model_dir) / p.version, {"trained_from": "database", "questions": len(rows),
                                                           "holdout": holdout})
            with st.SessionLocal() as s:
                st.search.sync_registry(s)
                s.add(AuditLog(user_id=user.id, action="model.train", target=p.version))
                s.commit()
        except Exception:
            log.exception("training failed")
    threading.Thread(target=job, daemon=True).start()
    return {"status": "started"}


@router.post("/datasets", status_code=201)
def upload_dataset(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db),
                   user: User = Depends(admin_only)):
    """Import CSV/JSON/JSONL rows as questions with accepted answers (dataset labels kept)."""
    from ai_engine.data import DatasetError, clean, load_dataset
    from scripts.seed_demo import import_rows
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".csv", ".json", ".jsonl"):
        raise AppError("bad_format", "Upload .csv, .json or .jsonl", 400)
    data = file.file.read(20_000_001)
    if len(data) > 20_000_000:
        raise AppError("too_large", "File larger than 20 MB", 400)
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            rows, stats = clean(load_dataset(tmp.name))
        except (DatasetError, ValueError, KeyError) as e:
            raise AppError("invalid_dataset", str(e), 400)
    n = import_rows(db, rows, owner=user)
    db.add(AuditLog(user_id=user.id, action="dataset.import", target=f"{file.filename}:{n}"))
    db.commit()  # make rows visible before other sessions reindex
    request.app.state.search.notify_changed()
    return {**stats, "imported_questions": n}


# ------------------------------------------------------------------ moderation
@router.get("/users")
def users(db: Session = Depends(get_db), _: User = Depends(staff), q: str | None = Query(None, max_length=50)):
    stmt = select(User).order_by(User.id.desc()).limit(200)
    if q:
        stmt = stmt.where(User.username.ilike(f"%{q}%"))
    return [{**UserOut.model_validate(u).model_dump(mode="json"), "is_active": u.is_active} for u in db.scalars(stmt)]


@router.put("/users/{uid}")
def update_user(uid: int, payload: dict, db: Session = Depends(get_db), admin: User = Depends(admin_only)):
    u = db.get(User, uid)
    if not u:
        raise AppError("not_found", "User not found", 404)
    if "role" in payload:
        if payload["role"] not in [r.value for r in Role]:
            raise AppError("validation_error", "Unknown role", 422)
        if u.id == admin.id and payload["role"] != "admin":
            raise AppError("forbidden", "You cannot demote yourself", 403)
        u.role = Role(payload["role"])
    if "is_active" in payload:
        u.is_active = bool(payload["is_active"])
    db.add(AuditLog(user_id=admin.id, action="user.update", target=str(uid)))
    return {"ok": True}


@router.get("/reports")
def reports(db: Session = Depends(get_db), _: User = Depends(staff)):
    return [{"id": r.id, "question_id": r.question_id, "answer_id": r.answer_id, "reason": r.reason,
             "status": r.status, "created_at": r.created_at.isoformat()}
            for r in db.scalars(select(Report).order_by(Report.id.desc()).limit(200))]


@router.put("/reports/{rid}")
def resolve_report(rid: int, payload: dict, db: Session = Depends(get_db), _: User = Depends(staff)):
    r = db.get(Report, rid)
    if not r:
        raise AppError("not_found", "Report not found", 404)
    r.status = "resolved" if payload.get("status") == "resolved" else "dismissed"
    return {"ok": True}


@router.post("/categories", status_code=201)
def create_category(data: CategoryIn, db: Session = Depends(get_db), _: User = Depends(staff)):
    if db.scalar(select(Category).where(Category.name == data.name)):
        raise AppError("conflict", "Category exists", 409)
    c = Category(**data.model_dump())
    db.add(c)
    db.flush()
    return CategoryOut.model_validate(c).model_dump()


@router.delete("/categories/{cid}", status_code=204)
def delete_category(cid: int, db: Session = Depends(get_db), _: User = Depends(admin_only)):
    c = db.get(Category, cid)
    if c:
        db.delete(c)


@router.delete("/tags/{tid}", status_code=204)
def delete_tag(tid: int, db: Session = Depends(get_db), _: User = Depends(staff)):
    t = db.get(Tag, tid)
    if t:
        db.delete(t)


@router.get("/audit-log")
def audit(db: Session = Depends(get_db), _: User = Depends(admin_only)):
    return [{"id": a.id, "user_id": a.user_id, "action": a.action, "target": a.target,
             "created_at": a.created_at.isoformat()} for a in db.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(200))]


@router.get("/research")
def research(_: User = Depends(staff)):
    """Latest offline experiment results written by scripts/evaluate.py (None if never run)."""
    import json
    p = Path(__file__).resolve().parents[4] / "data/evaluation/results.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text(encoding="utf-8"))
    return {"summary": r["summary"], "by_language": r["by_language"], "performance": r["performance"]}
