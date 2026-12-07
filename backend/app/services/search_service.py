"""Bridges the AI pipeline and the database.

- Loads the ACTIVE model bundle from model_registry at startup (bootstraps the newest bundle on a
  fresh install only — later changes require an explicit, evaluated admin activation).
- Keeps the lexical index + precomputed embeddings in memory; embeddings are cached in
  question_embeddings per model version, so a search never re-encodes the corpus.
- Reindexes after any question/answer change. A Redis-shared index version and active-model key keep
  every worker process consistent and invalidate the search cache.
"""
import hashlib
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from ai_engine.inference import IndexedQuestion, SearchPipeline
from ai_engine.preprocessing import normalize
from app.core.errors import AppError
from app.models import (Answer, AuditLog, ModelRegistry, ModelStatus, Question, QuestionEmbedding,
                        QuestionStatus, RelevanceJudgment, SearchQuery, SearchResult)

log = logging.getLogger("search")


CTR_PRIOR = 5  # judgments of "virtual" zero relevance: a few votes cannot move ranking much


def shrunk_ctr(grade_sum: float, n: int) -> float:
    """Mean feedback grade in [0,1], shrunk toward 0 until many distinct users agree."""
    return (grade_sum / 3) / (n + CTR_PRIOR) if n else 0.0


class SearchService:
    def __init__(self, SessionLocal: sessionmaker, redis, settings):
        self.SessionLocal, self.redis, self.settings = SessionLocal, redis, settings
        self.pipeline: SearchPipeline | None = None
        self.model_version: str | None = None
        self.generation = 0          # Redis-shared index version this process has indexed
        self._lock = threading.RLock()

    # Cross-worker freshness: every write bumps a shared counter in Redis; each worker reindexes
    # lazily when its local generation is behind. The search cache key uses the shared counter.
    VERSION_KEY = "qa:index_version"
    MODEL_KEY = "qa:active_model"

    def _shared_version(self) -> int:
        try:
            return int(self.redis.get(self.VERSION_KEY) or 0)
        except Exception:
            return self.generation

    def notify_changed(self) -> None:
        self.bump_version()
        self.reindex()

    # ------------------------------------------------------------ models
    def sync_registry(self, db: Session) -> None:
        root = Path(self.settings.model_dir)
        known = set(db.scalars(select(ModelRegistry.model_version)))
        for meta_path in sorted(root.glob("*/meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["version"] not in known:  # several workers may do this at once → ON CONFLICT
                db.execute(pg_insert(ModelRegistry).values(
                    model_name="hybrid-ranker", model_version=meta["version"],
                    model_type=f"siamese-{meta['backend']}+lambdamart", model_path=str(meta_path.parent),
                    status=ModelStatus.candidate, evaluation_metrics=meta.get("metrics") or None,
                ).on_conflict_do_nothing(index_elements=["model_version"]))
        db.flush()
        if not db.scalar(select(ModelRegistry).where(ModelRegistry.status == ModelStatus.active)):
            newest = db.scalar(select(ModelRegistry).order_by(ModelRegistry.created_at.desc(), ModelRegistry.id.desc()))
            if newest:
                newest.status = ModelStatus.active
                db.add(AuditLog(action="model.bootstrap_activate", target=newest.model_version))
                log.warning("no active model: bootstrapped %s", newest.model_version)

    def load_active(self) -> None:
        with self.SessionLocal() as db:
            self.sync_registry(db)
            db.commit()
            m = db.scalar(select(ModelRegistry).where(ModelRegistry.status == ModelStatus.active))
        if not m:
            log.error("no model bundle found in %s — run scripts/train.py", self.settings.model_dir)
            return
        self._swap(self._build(m.model_path, m.model_version), m.model_version)

    def _build(self, path: str, version: str) -> SearchPipeline:
        """Load and fully index a pipeline BEFORE it becomes visible to searches."""
        p = SearchPipeline.load(path)
        p.candidate_limit = self.settings.candidate_limit
        p.version = p.encoder.version = version
        p._generation = self._index_into(p, version)
        return p

    def _swap(self, p: SearchPipeline, version: str) -> None:
        with self._lock:
            self.pipeline, self.model_version, self.generation = p, version, p._generation
        try:
            self.redis.set(self.MODEL_KEY, version)
        except Exception:
            pass

    def activate(self, db: Session, model: ModelRegistry, user_id: int) -> None:
        holdout = (model.evaluation_metrics or {}).get("holdout") or {}
        if holdout.get("NDCG@10") is None or not holdout.get("queries"):
            raise AppError("not_evaluated", "This model has no held-out evaluation; it cannot be activated", 409)
        p = self._build(model.model_path, model.model_version)  # validate + index BEFORE switching
        for other in db.scalars(select(ModelRegistry).where(ModelRegistry.status == ModelStatus.active)):
            other.status = ModelStatus.retired
        model.status = ModelStatus.active
        db.add(AuditLog(user_id=user_id, action="model.activate", target=model.model_version))
        db.commit()  # other workers read the registry when they see the Redis announcement
        self._swap(p, model.model_version)

    # ------------------------------------------------------------ index
    @property
    def indexed_count(self) -> int:
        return self.pipeline.size if self.pipeline else 0

    def _load_questions(self, db: Session) -> list[IndexedQuestion]:
        acnt = (select(Answer.question_id, func.count().label("n"), func.bool_or(Answer.is_accepted).label("acc"))
                .group_by(Answer.question_id).subquery())
        best = (select(Answer.question_id, func.string_agg(Answer.answer_text, " ").label("txt"))
                .group_by(Answer.question_id).subquery())
        rows = db.execute(select(Question, acnt.c.n, acnt.c.acc, best.c.txt)
                          .outerjoin(acnt, acnt.c.question_id == Question.id)
                          .outerjoin(best, best.c.question_id == Question.id)
                          .where(Question.status != QuestionStatus.closed).order_by(Question.id)).all()
        return [IndexedQuestion(q.id, q.title, q.body or "", (txt or "")[:4000], q.category.name if q.category else "",
                                [t.name for t in q.tags], q.language, q.votes_count, n or 0, bool(acc),
                                q.duplicate_group) for q, n, acc, txt in rows]

    def _store_embeddings(self, db: Session, vecs: dict[int, np.ndarray]) -> None:
        for qid, v in vecs.items():  # concurrent workers may embed the same question → ON CONFLICT
            db.execute(pg_insert(QuestionEmbedding).values(
                question_id=qid, model_version=self.model_version or "", vector=np.asarray(v, np.float32).tobytes(),
            ).on_conflict_do_nothing())

    def _index_into(self, p: SearchPipeline, version: str) -> int:
        """Index current DB content into pipeline p; returns the shared version it reflects."""
        from ai_engine.preprocessing import semantic_text
        shared = self._shared_version()          # read BEFORE loading so a concurrent write is not missed
        with self.SessionLocal() as db:
            qs = self._load_questions(db)
            cached = {qid: np.frombuffer(vec, dtype=np.float32) for qid, vec in db.execute(
                select(QuestionEmbedding.question_id, QuestionEmbedding.vector)
                .where(QuestionEmbedding.model_version == version))}
            missing = [q for q in qs if q.id not in cached]
            if missing:
                vecs = p.encoder.encode([semantic_text(f"{q.title} {q.body}".strip()) for q in missing])
                new = {q.id: v for q, v in zip(missing, vecs)}
                cached.update(new)
                for qid, v in new.items():
                    db.execute(pg_insert(QuestionEmbedding).values(
                        question_id=qid, model_version=version, vector=np.asarray(v, np.float32).tobytes(),
                    ).on_conflict_do_nothing())
                db.commit()
            p.index(qs, embeddings=cached)
            p.ctr = self._ctr(db)
        log.info("indexed %d questions (%d newly embedded) for model %s", len(qs), len(missing), version)
        return shared

    def reindex(self) -> None:
        if not self.pipeline:
            return
        with self._lock:
            self.generation = self._index_into(self.pipeline, self.model_version)

    @staticmethod
    def invalidate_embeddings(db: Session, question_id: int) -> None:
        """Title/body changed: drop cached vectors (all model versions) so they are re-encoded."""
        db.execute(delete(QuestionEmbedding).where(QuestionEmbedding.question_id == question_id))

    def bump_version(self) -> None:
        try:
            self.redis.incr(self.VERSION_KEY)
        except Exception:
            pass

    def _ctr(self, db: Session) -> dict[int, float]:
        """Historical relevance signal: mean feedback grade per question (0-1), from past searches only."""
        rows = db.execute(select(RelevanceJudgment.candidate_question_id, func.sum(RelevanceJudgment.relevance_grade),
                                 func.count(func.distinct(RelevanceJudgment.user_id)))
                          .group_by(RelevanceJudgment.candidate_question_id)).all()
        return {qid: shrunk_ctr(float(total), int(n)) for qid, total, n in rows}

    # ------------------------------------------------------------ search
    def search(self, db: Session, query: str, top_k: int, user_id: int | None, category_id: int | None = None,
               language: str | None = None, log: bool = True) -> dict:
        if not self.pipeline:  # e.g. this worker lost a startup race or started before a model existed
            try:
                self.load_active()
            except Exception:
                log.exception("lazy model load failed")
        if not self.pipeline:
            raise AppError("model_not_ready", "Search model is not loaded yet", 503)
        t0 = time.perf_counter()
        try:
            shared_model = self.redis.get(self.MODEL_KEY)
        except Exception:
            shared_model = None
        if shared_model and shared_model != self.model_version:
            self.load_active()   # another worker activated a new model (built fully before swap)
        elif self._shared_version() != self.generation:
            self.reindex()
        key = "search:" + hashlib.sha256(
            f"{self.model_version}|{self.generation}|{normalize(query)}|{top_k}|{category_id}|{language}".encode()).hexdigest()
        cached = None
        try:
            cached = self.redis.get(key)
        except Exception:
            pass
        if cached:
            payload = json.loads(cached)
        else:
            restrict = set(db.scalars(select(Question.id).where(Question.category_id == category_id))) \
                if category_id else None   # candidates come from the whole category, not a top-50 post-filter
            with self._lock:
                out = self.pipeline.search(query, top_k=top_k, restrict_ids=restrict, query_language=language)
            hits = out.results
            payload = {"language": out.language, "total_candidates": out.total_candidates,
                       "low_confidence": out.low_confidence,
                       "timings_ms": out.timings_ms,
                       "hits": [{"question_id": h.question_id, "retrieval_scores": h.retrieval_scores,
                                 "semantic_score": h.semantic_score, "ranking_score": h.ranking_score} for h in hits]}
            try:
                self.redis.setex(key, self.settings.search_cache_seconds, json.dumps(payload))
            except Exception:
                pass
        if not log:  # UI lookups (related questions, duplicate check) are not user searches
            return {"query_id": None, "latency_ms": (time.perf_counter() - t0) * 1000, "cached": bool(cached), **payload}
        sq = SearchQuery(user_id=user_id, query_text=query, language=payload["language"],
                         model_version=self.model_version, total_candidates=payload["total_candidates"],
                         latency_ms=(time.perf_counter() - t0) * 1000)
        db.add(sq)
        db.flush()
        for r, h in enumerate(payload["hits"], 1):
            db.add(SearchResult(query_id=sq.id, question_id=h["question_id"],
                                retrieval_score=float(sum(h["retrieval_scores"].values())),
                                semantic_score=h["semantic_score"], ranking_score=h["ranking_score"],
                                ranking_position=r))
        return {"query_id": sq.id, "latency_ms": sq.latency_ms, "cached": bool(cached), **payload}

    def evaluate(self, model: ModelRegistry) -> dict:
        """In-sample check on duplicate-group labels in the DB (informational; activation uses the bundle's held-out metrics)."""
        from ai_engine.evaluation.metrics import mrr, ndcg_at
        from ai_engine.inference import grade
        p = SearchPipeline.load(model.model_path)
        with self.SessionLocal() as db:
            qs = self._load_questions(db)
        p.index(qs)
        p.ctr = {}
        labelled = [q for q in qs if q.group and sum(1 for c in qs if c.group == q.group) > 1]
        nd, bins = [], []
        for q in labelled:
            res = p.search(q.title, top_k=10, exclude_ids={q.id}).results
            g = [grade(q, p.qs[p.pos[h.question_id]]) for h in res]
            nd.append(ndcg_at(g, [grade(q, c) for c in qs if c.id != q.id], 10))
            bins.append([x == 3 for x in g])
        return {"evaluation": {"queries": len(labelled), "NDCG@10": float(np.mean(nd)) if nd else None,
                               "MRR": mrr(bins) if bins else None,
                               "note": "labels from current database (may overlap the model's training data)",
                               "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S")}}
