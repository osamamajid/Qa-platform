"""Votes, comments, notifications, reports, users, categories, tags."""
from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, rate_limit
from app.core.errors import AppError
from app.database.session import get_db
from app.models import Answer, Category, Comment, Notification, Question, QuestionTag, Report, Tag, User, Vote
from app.schemas import (AnswerOut, CategoryOut, CommentIn, CommentOut, ReportIn, TagOut, UserBrief, UserOut,
                         UserUpdate, VoteIn)
from app.services import qa_service as qa

router = APIRouter(tags=["community"])
_write = rate_limit("write", "write_rate_limit_per_minute")


@router.post("/votes", dependencies=[Depends(_write)])
def vote(data: VoteIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return {"votes_count": qa.cast_vote(db, user, data.question_id, data.answer_id, data.vote_type)}


@router.post("/comments", status_code=201, dependencies=[Depends(_write)])
def comment(data: CommentIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    target = db.get(Question, data.question_id) if data.question_id else db.get(Answer, data.answer_id)
    if not target:
        raise AppError("not_found", "Target not found", 404)
    c = Comment(user_id=user.id, question_id=data.question_id, answer_id=data.answer_id, content=data.content)
    db.add(c)
    qa.notify(db, target.user_id, "comment", f"{user.username} علّق: {data.content[:80]}", user.id)
    db.flush()
    db.refresh(c)
    return CommentOut.model_validate(c).model_dump(mode="json")


@router.get("/notifications")
def notifications(db: Session = Depends(get_db), user: User = Depends(get_current_user),
                  unread_only: bool = False):
    stmt = select(Notification).where(Notification.user_id == user.id)
    if unread_only:
        stmt = stmt.where(~Notification.is_read)
    items = db.scalars(stmt.order_by(Notification.created_at.desc()).limit(50))
    unread = db.scalar(select(func.count()).where(Notification.user_id == user.id, ~Notification.is_read))
    return {"items": [{"id": n.id, "notification_type": n.notification_type, "content": n.content,
                       "is_read": n.is_read, "created_at": n.created_at.isoformat()} for n in items], "unread": unread}


@router.post("/notifications/{nid}/read")
def read_notification(nid: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    n = db.get(Notification, nid)
    if not n or n.user_id != user.id:
        raise AppError("not_found", "Notification not found", 404)
    n.is_read = True
    return {"ok": True}


@router.post("/reports", status_code=201, dependencies=[Depends(_write)])
def report(data: ReportIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if not (db.get(Question, data.question_id) if data.question_id else db.get(Answer, data.answer_id)):
        raise AppError("not_found", "Reported post not found", 404)
    db.add(Report(user_id=user.id, question_id=data.question_id, answer_id=data.answer_id, reason=data.reason))
    return {"ok": True}


# ------------------------------------------------------------------ users
@router.get("/users/me")
def me(user: User = Depends(get_current_user)):
    return UserOut.model_validate(user).model_dump(mode="json")


@router.put("/users/me")
def update_me(data: UserUpdate, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    for k, v in data.model_dump(exclude_unset=True).items():
        setattr(user, k, v)
    db.flush()
    return UserOut.model_validate(user).model_dump(mode="json")


@router.get("/users/{uid}")
def profile(uid: int, db: Session = Depends(get_db)):
    u = db.get(User, uid)
    if not u or not u.is_active:
        raise AppError("not_found", "User not found", 404)
    qs = list(db.scalars(select(Question).where(Question.user_id == uid).order_by(Question.created_at.desc()).limit(20)).unique())
    ans = list(db.scalars(select(Answer).where(Answer.user_id == uid).order_by(Answer.created_at.desc()).limit(20)).unique())
    titles = dict(db.execute(select(Question.id, Question.title).where(Question.id.in_([a.question_id for a in ans]))).all())
    votes_cast = db.scalar(select(func.count()).where(Vote.user_id == uid))
    return {"user": {**UserBrief.model_validate(u).model_dump(mode="json"), "biography": u.biography,
                     "created_at": u.created_at.isoformat(), "role": u.role.value},
            "stats": {"questions": db.scalar(select(func.count()).where(Question.user_id == uid)),
                      "answers": db.scalar(select(func.count()).where(Answer.user_id == uid)),
                      "accepted": db.scalar(select(func.count()).where(Answer.user_id == uid, Answer.is_accepted)),
                      "votes_cast": votes_cast},
            "questions": qa.summaries(db, qs),
            "answers": [{**AnswerOut.model_validate(a).model_dump(mode="json"), "question_title": titles.get(a.question_id)}
                        for a in ans]}


# ------------------------------------------------------------------ taxonomy
@router.get("/categories")
def categories(db: Session = Depends(get_db)):
    counts = dict(db.execute(select(Question.category_id, func.count()).group_by(Question.category_id)).all())
    return [{**CategoryOut.model_validate(c).model_dump(), "questions_count": counts.get(c.id, 0)}
            for c in db.scalars(select(Category).order_by(Category.name))]


@router.get("/tags")
def tags(db: Session = Depends(get_db), limit: int = Query(50, ge=1, le=500), q: str | None = Query(None, max_length=50)):
    stmt = (select(Tag, func.count(QuestionTag.question_id).label("n")).outerjoin(QuestionTag)
            .group_by(Tag.id).order_by(func.count(QuestionTag.question_id).desc(), Tag.name).limit(limit))
    if q:
        stmt = stmt.where(Tag.name.ilike(f"{q.lower()}%"))
    return [{**TagOut.model_validate(t).model_dump(), "questions_count": n} for t, n in db.execute(stmt)]
