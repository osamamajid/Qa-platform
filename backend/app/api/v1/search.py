from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import enforce_rate, get_current_user, get_current_user_optional, rate_limit
from app.core.errors import AppError
from app.database.session import get_db
from app.models import Answer, Question, RelevanceJudgment, SearchQuery, SearchResult, User
from app.schemas import FeedbackIn, SearchIn

router = APIRouter(tags=["search"])


@router.post("/search")
def search(data: SearchIn, request: Request, db: Session = Depends(get_db),
           user: User | None = Depends(get_current_user_optional)):
    st = request.app.state
    is_user_search = data.purpose == "search"
    enforce_rate(request, db, "search" if is_user_search else "lookup",
                 st.settings.search_rate_limit_per_minute if is_user_search else st.settings.lookup_rate_limit_per_minute)
    svc = st.search
    lang = None if data.language in (None, "auto") else data.language
    res = svc.search(db, data.query, data.top_k, user.id if user else None, data.category_id,
                     language=lang, log=is_user_search)
    ids = [h["question_id"] for h in res["hits"]]
    qs = {q.id: q for q in db.scalars(select(Question).where(Question.id.in_(ids))).unique()}
    answers: dict[int, list[Answer]] = {}
    for a in db.scalars(select(Answer).where(Answer.question_id.in_(ids))
                        .order_by(Answer.is_accepted.desc(), Answer.votes_count.desc(), Answer.id)).unique():
        answers.setdefault(a.question_id, []).append(a)

    def ans(a: Answer | None):
        return None if a is None else {"answer_id": a.id, "text": a.answer_text, "votes_count": a.votes_count,
                                       "is_accepted": a.is_accepted,
                                       "author": a.author.username if a.author else None}

    results = []
    for rank, h in enumerate((h for h in res["hits"] if h["question_id"] in qs), 1):
        q = qs[h["question_id"]]
        al = answers.get(q.id, [])
        accepted = next((a for a in al if a.is_accepted), None)
        results.append({
            "rank": rank, "question_id": q.id, "title": q.title, "body": q.body[:300],
            "url": f"/questions/{q.id}", "language": q.language,
            "category": q.category.name if q.category else None, "tags": [t.name for t in q.tags],
            "votes_count": q.votes_count, "answers_count": len(al),
            "retrieval_scores": {k: round(v, 4) for k, v in h["retrieval_scores"].items()},
            "semantic_score": round(h["semantic_score"], 4),   # cosine similarity in [-1, 1], not a probability
            "ranking_score": round(h["ranking_score"], 4),     # LambdaMART relevance score (relative), not a probability
            "accepted_answer": ans(accepted),
            "top_answer": ans(al[0]) if al and not accepted else None,
        })
    return {"query_id": res["query_id"], "query": data.query, "language": res["language"],
            "model_version": svc.model_version, "total_candidates": res["total_candidates"],
            "low_confidence": res["low_confidence"],
            "latency_ms": round(res["latency_ms"], 1), "cached": res["cached"], "results": results}


@router.post("/search/{query_id}/feedback", status_code=201,
             dependencies=[Depends(rate_limit("write", "write_rate_limit_per_minute"))])
def feedback(query_id: int, data: FeedbackIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    sq = db.get(SearchQuery, query_id)
    if not sq:
        raise AppError("not_found", "Search not found", 404)
    if sq.user_id is not None and sq.user_id != user.id:
        raise AppError("forbidden", "You can only rate your own searches", 403)
    shown = db.scalar(select(SearchResult.id).where(SearchResult.query_id == query_id,
                                                   SearchResult.question_id == data.question_id))
    if not shown:
        raise AppError("not_in_results", "This question was not returned by that search", 400)
    grade = 3 if data.helpful else 0
    existing = db.scalar(select(RelevanceJudgment).where(
        RelevanceJudgment.query_id == query_id, RelevanceJudgment.candidate_question_id == data.question_id,
        RelevanceJudgment.user_id == user.id))
    if existing:
        existing.relevance_grade = grade
    else:
        db.add(RelevanceJudgment(query_id=query_id, candidate_question_id=data.question_id,
                                 relevance_grade=grade, user_id=user.id))
    return {"relevance_grade": grade}
