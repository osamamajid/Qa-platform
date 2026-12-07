"""Question/answer domain logic: serialization, tags, votes, reputation, notifications."""
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.models import Answer, Notification, Question, Tag, Vote
from app.schemas import AnswerOut, QuestionOut, QuestionSummary

REP = {("question", 1): 10, ("answer", 1): 10, ("question", -1): -2, ("answer", -1): -2}
REP_ACCEPTED = 15


def get_tags(db: Session, names: list[str]) -> list[Tag]:
    out = []
    for n in names:
        t = db.scalar(select(Tag).where(Tag.name == n)) or Tag(name=n)
        db.add(t)
        out.append(t)
    return out


def answer_stats(db: Session, qids: list[int]) -> dict[int, tuple[int, bool]]:
    if not qids:
        return {}
    rows = db.execute(select(Answer.question_id, func.count(), func.bool_or(Answer.is_accepted))
                      .where(Answer.question_id.in_(qids)).group_by(Answer.question_id)).all()
    return {q: (n, bool(a)) for q, n, a in rows}


def summaries(db: Session, qs: list[Question]) -> list[dict]:
    st = answer_stats(db, [q.id for q in qs])
    out = []
    for q in qs:
        s = QuestionSummary.model_validate(q)
        s.answers_count, s.has_accepted = st.get(q.id, (0, False))
        out.append(s.model_dump(mode="json"))
    return out


def my_votes(db: Session, user_id: int | None, question_id: int | None = None, answer_ids=()) -> dict:
    if not user_id:
        return {}
    conds = []
    if question_id:
        conds.append(Vote.question_id == question_id)
    if answer_ids:
        conds.append(Vote.answer_id.in_(list(answer_ids)))
    from sqlalchemy import or_
    rows = db.scalars(select(Vote).where(Vote.user_id == user_id, or_(*conds))) if conds else []
    return {("q", v.question_id) if v.question_id else ("a", v.answer_id): v.vote_type for v in rows}


def question_detail(db: Session, q: Question, user_id: int | None) -> dict:
    from app.models import Comment
    out = QuestionOut.model_validate(q)
    answers = list(q.answers)
    out.answers_count = len(answers)
    out.has_accepted = any(a.is_accepted for a in answers)
    votes = my_votes(db, user_id, q.id, [a.id for a in answers])
    out.my_vote = votes.get(("q", q.id), 0)
    out.answers = []
    for a in answers:
        ao = AnswerOut.model_validate(a)
        ao.my_vote = votes.get(("a", a.id), 0)
        out.answers.append(ao)
    out.comments = list(db.scalars(select(Comment).where(Comment.question_id == q.id).order_by(Comment.created_at)))
    return out.model_dump(mode="json")


def notify(db: Session, user_id: int | None, kind: str, content: str, actor_id: int | None = None):
    if user_id and user_id != actor_id:
        db.add(Notification(user_id=user_id, notification_type=kind, content=content[:500]))


def cast_vote(db: Session, user, question_id: int | None, answer_id: int | None, vote_type: int) -> int:
    from app.models import User
    target = db.get(Question, question_id) if question_id else db.get(Answer, answer_id)
    if not target:
        raise AppError("not_found", "Target not found", 404)
    if target.user_id == user.id:
        raise AppError("own_post", "You cannot vote on your own post", 400)
    kind = "question" if question_id else "answer"
    owner = db.get(User, target.user_id) if target.user_id else None
    existing = db.scalar(select(Vote).where(Vote.user_id == user.id,
                                            Vote.question_id == question_id if question_id else Vote.answer_id == answer_id))
    if existing:  # undo previous vote: reverse exactly what was applied
        target.votes_count -= existing.vote_type
        if owner:
            owner.reputation = max(1, owner.reputation - existing.rep_delta)
        same = existing.vote_type == vote_type
        db.delete(existing)
        db.flush()
        if same:  # clicking the same arrow again removes the vote
            return target.votes_count
    delta = 0
    if owner:
        new = max(1, owner.reputation + REP[(kind, vote_type)])
        delta, owner.reputation = new - owner.reputation, new
    db.add(Vote(user_id=user.id, question_id=question_id, answer_id=answer_id, vote_type=vote_type, rep_delta=delta))
    target.votes_count += vote_type
    db.flush()
    return target.votes_count


def reverse_answer_reputation(db: Session, a: Answer) -> None:
    """Undo reputation earned by an answer (votes + accepted bonus) before it is deleted."""
    from app.models import User
    if not a.user_id:
        return
    owner = db.get(User, a.user_id)
    earned = db.scalar(select(func.coalesce(func.sum(Vote.rep_delta), 0)).where(Vote.answer_id == a.id)) or 0
    q = db.get(Question, a.question_id)
    if a.is_accepted and q and q.user_id != a.user_id:
        earned += REP_ACCEPTED
    owner.reputation = max(1, owner.reputation - earned)


def reverse_question_reputation(db: Session, q: Question) -> None:
    from app.models import User
    for a in list(q.answers):
        reverse_answer_reputation(db, a)
    if q.user_id:
        owner = db.get(User, q.user_id)
        earned = db.scalar(select(func.coalesce(func.sum(Vote.rep_delta), 0)).where(Vote.question_id == q.id)) or 0
        owner.reputation = max(1, owner.reputation - earned)
