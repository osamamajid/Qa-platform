from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request, Response
from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from ai_engine.preprocessing import detect_language
from app.api.deps import get_current_user, get_current_user_optional, is_staff, rate_limit
from app.core.errors import AppError
from app.database.session import get_db
from app.models import Answer, AuditLog, Category, Question, QuestionTag, Tag, User
from app.schemas import AnswerIn, AnswerOut, AnswerUpdate, QuestionIn, QuestionUpdate
from app.services import qa_service as qa

router = APIRouter(tags=["questions"])
_write = rate_limit("write", "write_rate_limit_per_minute")
SORTS = {"recent": Question.created_at.desc(), "votes": Question.votes_count.desc(),
         "views": Question.views_count.desc()}


def _reindex(request: Request, bg: BackgroundTasks, db: Session):
    """Commit first so the background reindex (which uses its own session) sees the change."""
    db.commit()
    svc = getattr(request.app.state, "search", None)
    if svc:
        svc.bump_version()          # synchronous: every worker sees the change before the response
        bg.add_task(svc.reindex)    # warm this worker's index in the background


def _get_q(db, qid) -> Question:
    q = db.get(Question, qid)
    if not q:
        raise AppError("not_found", "Question not found", 404)
    return q


def _check_category(db, cid: int | None):
    if cid is not None and not db.get(Category, cid):
        raise AppError("validation_error", "Unknown category", 422,
                       {"errors": [{"loc": ["body", "category_id"], "msg": "unknown category"}]})


def _can_edit(user: User, owner_id: int | None):
    if not (is_staff(user) or user.id == owner_id):
        raise AppError("forbidden", "You can only change your own posts", 403)


@router.get("/questions")
def list_questions(db: Session = Depends(get_db), page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100),
                   sort: str = Query("recent", pattern="^(recent|votes|views|unanswered)$"),
                   tag: str | None = None, category_id: int | None = None, user_id: int | None = None,
                   q: str | None = Query(None, max_length=200)):
    stmt = select(Question)
    if tag:
        stmt = stmt.join(QuestionTag).join(Tag).where(Tag.name == tag.lower())
    if category_id:
        stmt = stmt.where(Question.category_id == category_id)
    if user_id:
        stmt = stmt.where(Question.user_id == user_id)
    if q:
        stmt = stmt.where(func.to_tsvector("simple", Question.title + " " + Question.body)
                          .op("@@")(func.plainto_tsquery("simple", q)))
    if sort == "unanswered":
        stmt = stmt.where(~select(Answer.id).where(Answer.question_id == Question.id).exists())
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = list(db.scalars(stmt.order_by(SORTS.get(sort, Question.created_at.desc()), Question.id.desc())
                           .offset((page - 1) * page_size).limit(page_size)).unique())
    return {"items": qa.summaries(db, rows), "total": total, "page": page, "page_size": page_size}


@router.post("/questions", status_code=201, dependencies=[Depends(_write)])
def create_question(data: QuestionIn, request: Request, bg: BackgroundTasks, db: Session = Depends(get_db),
                    user: User = Depends(get_current_user)):
    _check_category(db, data.category_id)
    q = Question(user_id=user.id, title=data.title, body=data.body, category_id=data.category_id,
                 language=data.language or detect_language(f"{data.title} {data.body}"))
    q.tags = qa.get_tags(db, data.tags)
    db.add(q)
    db.flush()
    db.refresh(q)
    _reindex(request, bg, db)
    return qa.question_detail(db, q, user.id)


@router.get("/questions/{qid}")
def get_question(qid: int, db: Session = Depends(get_db), user: User | None = Depends(get_current_user_optional)):
    q = _get_q(db, qid)
    db.execute(update(Question).where(Question.id == qid).values(views_count=Question.views_count + 1))
    db.refresh(q)
    return qa.question_detail(db, q, user.id if user else None)


@router.put("/questions/{qid}", dependencies=[Depends(_write)])
def update_question(qid: int, data: QuestionUpdate, request: Request, bg: BackgroundTasks,
                    db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    q = _get_q(db, qid)
    _can_edit(user, q.user_id)
    _check_category(db, data.category_id)
    if data.status is not None and data.status != q.status.value and not is_staff(user):
        raise AppError("forbidden", "Only moderators can open or close questions", 403)
    if (data.title is not None and data.title != q.title) or (data.body is not None and data.body != q.body):
        from app.services.search_service import SearchService
        SearchService.invalidate_embeddings(db, q.id)
    for f in ("title", "body", "category_id", "status"):
        v = getattr(data, f)
        if v is not None:
            setattr(q, f, v)
    if data.tags is not None:
        q.tags = qa.get_tags(db, [t.strip().lower() for t in data.tags if t.strip()])
    if user.id != q.user_id:
        db.add(AuditLog(user_id=user.id, action="question.moderate_edit", target=str(qid)))
    db.flush()
    db.refresh(q)
    _reindex(request, bg, db)
    return qa.question_detail(db, q, user.id)


@router.delete("/questions/{qid}", status_code=204)
def delete_question(qid: int, request: Request, bg: BackgroundTasks, db: Session = Depends(get_db),
                    user: User = Depends(get_current_user)):
    q = _get_q(db, qid)
    _can_edit(user, q.user_id)
    db.add(AuditLog(user_id=user.id, action="question.delete", target=str(qid)))
    qa.reverse_question_reputation(db, q)
    db.delete(q)
    _reindex(request, bg, db)
    return Response(status_code=204)


# ------------------------------------------------------------------ answers
@router.get("/questions/{qid}/answers")
def list_answers(qid: int, db: Session = Depends(get_db), user: User | None = Depends(get_current_user_optional)):
    q = _get_q(db, qid)
    votes = qa.my_votes(db, user.id if user else None, None, [a.id for a in q.answers])
    out = []
    for a in q.answers:
        ao = AnswerOut.model_validate(a)
        ao.my_vote = votes.get(("a", a.id), 0)
        out.append(ao.model_dump(mode="json"))
    return out


@router.post("/answers", status_code=201, dependencies=[Depends(_write)])
def create_answer(data: AnswerIn, request: Request, bg: BackgroundTasks, db: Session = Depends(get_db),
                  user: User = Depends(get_current_user)):
    q = _get_q(db, data.question_id)
    if q.status.value == "closed":
        raise AppError("closed", "This question is closed", 400)
    a = Answer(question_id=q.id, user_id=user.id, answer_text=data.answer_text)
    db.add(a)
    qa.notify(db, q.user_id, "answer", f"{user.username} أجاب على سؤالك: {q.title}", user.id)
    db.flush()
    db.refresh(a)
    _reindex(request, bg, db)
    return AnswerOut.model_validate(a).model_dump(mode="json")


def _get_a(db, aid) -> Answer:
    a = db.get(Answer, aid)
    if not a:
        raise AppError("not_found", "Answer not found", 404)
    return a


@router.put("/answers/{aid}", dependencies=[Depends(_write)])
def update_answer(aid: int, data: AnswerUpdate, request: Request, bg: BackgroundTasks,
                  db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    a = _get_a(db, aid)
    _can_edit(user, a.user_id)
    a.answer_text = data.answer_text
    db.flush()
    _reindex(request, bg, db)
    return AnswerOut.model_validate(a).model_dump(mode="json")


@router.delete("/answers/{aid}", status_code=204)
def delete_answer(aid: int, request: Request, bg: BackgroundTasks, db: Session = Depends(get_db),
                  user: User = Depends(get_current_user)):
    a = _get_a(db, aid)
    _can_edit(user, a.user_id)
    qa.reverse_answer_reputation(db, a)
    db.delete(a)
    _reindex(request, bg, db)
    return Response(status_code=204)


@router.post("/answers/{aid}/accept")
def accept_answer(aid: int, request: Request, bg: BackgroundTasks, db: Session = Depends(get_db),
                  user: User = Depends(get_current_user)):
    a = _get_a(db, aid)
    q = _get_q(db, a.question_id)
    if q.user_id != user.id:
        raise AppError("forbidden", "Only the question author can accept an answer", 403)
    prev = db.scalar(select(Answer).where(Answer.question_id == q.id, Answer.is_accepted))
    if prev and prev.id == a.id:
        return {"accepted_answer_id": a.id}
    if prev:
        prev.is_accepted = False
        if prev.user_id and prev.user_id != user.id:
            db.get(User, prev.user_id).reputation -= qa.REP_ACCEPTED
        db.flush()
    a.is_accepted = True
    if a.user_id and a.user_id != user.id:
        db.get(User, a.user_id).reputation += qa.REP_ACCEPTED
    qa.notify(db, a.user_id, "accepted", f"تم قبول إجابتك على: {q.title}", user.id)
    db.flush()
    _reindex(request, bg, db)
    return {"accepted_answer_id": a.id}
