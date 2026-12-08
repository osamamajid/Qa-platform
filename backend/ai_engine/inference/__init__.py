"""SearchPipeline — the only class the web app imports.

query → preprocess → BM25 top-N ∥ TF-IDF top-N (∥ dense top-N) → fusion → Siamese cosine
      → feature vector per candidate → LightGBM LambdaMART → top-k RankedHit
"""
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ai_engine.data import Row, hard_negatives
from ai_engine.preprocessing import char_ngrams, content_keywords, detect_language, extract_keywords, lexical_tokens
from ai_engine.ranking import FEATURES, LambdaMART
from ai_engine.retrieval import BM25Index, FaissIndex, Hit, TfidfIndex, _top, fuse


@dataclass
class IndexedQuestion:
    id: int
    title: str
    body: str = ""
    answer_text: str = ""
    category: str = ""
    tags: list[str] = field(default_factory=list)
    language: str = ""
    votes: int = 0
    answer_count: int = 0
    has_accepted: bool = False
    group: str | None = None  # dataset duplicate label (training/evaluation only)


@dataclass
class RankedHit:
    question_id: int
    rank: int
    retrieval_scores: dict
    semantic_score: float
    ranking_score: float


@dataclass
class SearchOutput:
    query: str
    language: str
    total_candidates: int
    results: list[RankedHit]
    timings_ms: dict
    low_confidence: bool = False   # no lexical evidence, or the top result shares none of the query keywords


def grade(q: IndexedQuestion, c: IndexedQuestion) -> int:
    """3 = same duplicate group, 2 = shares a tag, 1 = same category, 0 = unrelated."""
    if q.group is not None and q.group == c.group:
        return 3
    if set(t.lower() for t in q.tags) & set(t.lower() for t in c.tags):
        return 2
    return 1 if q.category and q.category == c.category else 0


def rows_to_questions(rows: list[Row]) -> list[IndexedQuestion]:
    return [IndexedQuestion(i, r.question_title, r.question_body, r.answer_text, r.category, r.tags,
                            r.language, answer_count=1 if r.answer_text else 0,
                            has_accepted=bool(r.answer_text), group=r.duplicate_group)
            for i, r in enumerate(rows)]


class SearchPipeline:
    def __init__(self, encoder, ranker: LambdaMART | None, candidate_limit: int = 50, use_dense: bool = True,
                 version: str = "untrained"):
        self.encoder, self.ranker = encoder, ranker
        self.candidate_limit, self.use_dense, self.version = candidate_limit, use_dense, version
        self.encoder.version = version
        self.ctr: dict[int, float] = {}
        self.index([])

    # ------------------------------------------------------------------ indexing
    def index(self, questions: list[IndexedQuestion], embeddings: dict[int, np.ndarray] | None = None):
        self.qs = list(questions)
        self.pos = {q.id: i for i, q in enumerate(self.qs)}
        docs = [f"{q.title} {q.body}".strip() for q in self.qs]
        self.bm25 = BM25Index(docs)
        self.tfidf = TfidfIndex(docs)
        self.tf_ans = TfidfIndex([q.answer_text for q in self.qs])
        t0 = time.perf_counter()
        if embeddings is not None and all(q.id in embeddings for q in self.qs):
            E = np.stack([embeddings[q.id] for q in self.qs]) if self.qs else np.zeros((0, 1), np.float32)
        else:
            E = self.encoder.encode(docs)   # raw text: each encoder normalizes for itself
        self.embed_ms = (time.perf_counter() - t0) * 1000
        self.dense = FaissIndex(E)
        self._tok = [set(lexical_tokens(d)) for d in docs]
        self._chr = [char_ngrams(q.title) for q in self.qs]
        self._df = Counter(t for s in self._tok for t in s)
        self._lex_cache: dict[str, tuple] = {}
        return self

    def _lex(self, query: str):
        """BM25 + TF-IDF (word, char) scores for the whole corpus, computed once per query."""
        hit = self._lex_cache.get(query)
        if hit is None:
            tw, tc = self.tfidf.parts(query)
            hit = (self.bm25.scores(query), tw, tc)
            if len(self._lex_cache) > 128:
                self._lex_cache.clear()
            self._lex_cache[query] = hit
        return hit

    def _qvec(self, query: str) -> np.ndarray:
        enc = getattr(self.encoder, "encode_query", None)   # ONNX encoders: LRU-cached
        return enc(query) if enc else self.encoder.encode([query])[0]

    def embeddings(self) -> dict[int, np.ndarray]:
        return {q.id: self.dense.E[i] for i, q in enumerate(self.qs)}

    @property
    def size(self) -> int:
        return len(self.qs)

    # ------------------------------------------------------------------ features
    LOW_CONF_TFIDF = 0.11  # below this max TF-IDF, with no BM25 hit, the query has no lexical evidence

    def _candidates(self, query, qvec, exclude, limit, restrict: set | None = None):
        n = self.size
        k = n if restrict is not None else min(n, limit + len(exclude))
        bm, tw, tc = self._lex(query)
        lists = [_top(bm, k, "bm25"), _top(0.5 * tw + 0.5 * tc, k, "tfidf")]
        if self.use_dense:
            lists.append(self.dense.search(qvec, k))
        keep = lambda h: self.qs[h.doc_idx].id not in exclude and (restrict is None or self.qs[h.doc_idx].id in restrict)  # noqa: E731
        lists = [[Hit(h.doc_idx, h.score, r + 1, h.source) for r, h in enumerate(x for x in l if keep(x))] for l in lists]
        return fuse(lists, limit=limit)

    def has_lexical_evidence(self, query: str, exclude: set | None = None) -> bool:
        if not self.size:
            return False
        bm, tw, tc = self._lex(query)
        bm, tf = bm.copy(), 0.5 * tw + 0.5 * tc
        for qid in exclude or ():
            if qid in self.pos:
                bm[self.pos[qid]] = tf[self.pos[qid]] = 0
        return bool(bm.max() > 0 or tf.max() >= self.LOW_CONF_TFIDF)

    def features(self, query: str, exclude_ids: set | None = None, limit: int | None = None,
                 restrict_ids: set | None = None, query_language: str | None = None):
        exclude = exclude_ids or set()
        limit = limit or self.candidate_limit
        qvec = self._qvec(query) if self.size else None
        cands = self._candidates(query, qvec, exclude, limit, restrict_ids) if self.size else []
        if not cands:
            return np.zeros((0, len(FEATURES))), []
        idx = np.array([c.doc_idx for c in cands])
        bm, tw, tc = self._lex(query)
        ans = self.tf_ans.scores(query)
        sia = self.dense.score_ids(qvec, idx)      # Siamese cosine for every candidate (FAISS found only the dense ones)
        dense_all = dict(zip(idx.tolist(), sia.tolist()))
        sia_rank = np.argsort(np.argsort(-sia)) + 1
        qtok, qchr = set(lexical_tokens(query)), char_ngrams(query)
        qkw = extract_keywords(query, 5, self._df, self.size)
        qlang, qnorm = query_language or detect_language(query), " ".join(lexical_tokens(query))
        top_cats = Counter(self.qs[c.doc_idx].category for c in sorted(
            cands, key=lambda c: c.ranks.get("bm25", 99))[:5])
        pseudo_cat = top_cats.most_common(1)[0][0] if top_cats else ""
        miss = limit + 1
        rows = []
        for j, c in enumerate(cands):
            d, q = c.doc_idx, self.qs[c.doc_idx]
            ct, cc = self._tok[d], self._chr[d]
            rows.append([
                bm[d], c.ranks.get("bm25", miss), tw[d] * .5 + tc[d] * .5, c.ranks.get("tfidf", miss),
                dense_all[d], c.ranks.get("dense", miss), c.fused,
                float("bm25" in c.ranks and "tfidf" in c.ranks),
                sia[j], sia_rank[j], tw[d], tc[d], ans[d],
                len(qtok & ct) / max(1, len(qtok | ct)), len(qchr & cc) / max(1, len(qchr | cc)),
                sum(k in ct for k in qkw) / max(1, len(qkw)), len(qtok),
                min(len(qtok), len(ct)) / max(1, len(qtok), len(ct)),
                float(qlang == (q.language or detect_language(q.title)) or qlang == "mixed"),
                float(q.category == pseudo_cat),
                sum(1 for t in q.tags if " ".join(lexical_tokens(t)) and " ".join(lexical_tokens(t)) in qnorm),
                q.answer_count, float(q.has_accepted), q.votes, self.ctr.get(q.id, 0.0),
            ])
        return np.asarray(rows, dtype=float), cands

    # ------------------------------------------------------------------ search
    def search(self, query: str, top_k: int = 10, exclude_ids: set | None = None, stage: str = "full",
               candidate_limit: int | None = None, restrict_ids: set | None = None,
               query_language: str | None = None) -> SearchOutput:
        t0 = time.perf_counter()
        limit = candidate_limit or self.candidate_limit
        exclude = exclude_ids or set()
        if stage in ("bm25", "tfidf", "siamese_only"):  # experiments A, B, D: single method over full corpus
            if not self.size:
                return SearchOutput(query, detect_language(query), 0, [], {})
            s = {"bm25": lambda: self._lex(query)[0], "tfidf": lambda: 0.5 * self._lex(query)[1] + 0.5 * self._lex(query)[2],
                 "siamese_only": lambda: self.dense.scores(self._qvec(query))}[stage]()
            order = [i for i in np.argsort(-s, kind="stable") if self.qs[i].id not in exclude][:top_k]
            hits = [RankedHit(self.qs[i].id, r + 1, {stage: float(s[i])}, float(s[i]) if stage == "siamese_only" else 0.0,
                              float(s[i])) for r, i in enumerate(order)]
            return SearchOutput(query, detect_language(query), len(order), hits,
                                {"total": (time.perf_counter() - t0) * 1000})
        X, cands = self.features(query, exclude, limit, restrict_ids, query_language)
        t1 = time.perf_counter()
        lang = query_language or detect_language(query)
        if not cands:
            return SearchOutput(query, lang, 0, [], {"total": (t1 - t0) * 1000}, True)
        if stage == "lexical":
            score = np.array([c.fused for c in cands])
        elif stage == "lexical+siamese":
            score = X[:, FEATURES.index("siamese")]
        elif self.ranker is None or len(cands) < 2:
            score = X[:, FEATURES.index("siamese")] + X[:, FEATURES.index("rrf")]
        else:
            score = self.ranker.predict(X)
        if stage == "full":
            m = self._rare_matches(query, cands)
            if m.any():   # candidates naming more of the rare terms come first; ties keep the ranker order
                score = score + m * (float(score.max() - score.min()) + 1.0)
        t2 = time.perf_counter()
        order = np.argsort(-score, kind="stable")[:top_k]
        hits = [RankedHit(self.qs[cands[o].doc_idx].id, r + 1, dict(cands[o].scores),
                          float(X[o, FEATURES.index("siamese")]), float(score[o])) for r, o in enumerate(order)]
        low = not self.has_lexical_evidence(query, exclude) or (stage == "full" and not self._on_topic(query, cands[order[0]]))
        return SearchOutput(query, lang, len(cands), hits,
                            {"features": (t1 - t0) * 1000, "ranking": (t2 - t1) * 1000,
                             "total": (time.perf_counter() - t0) * 1000}, bool(low))

    # A Latin-script query term found in at most RARE_TERM_DF questions names the topic: a product,
    # protocol or acronym (xss, mattermost, log4j). The Siamese model never learned terms that arrive
    # with new questions, so the ranker could bury the only questions that mention them.
    # Held-out NSURL effect: NDCG@10 -0.0001, MRR unchanged.
    RARE_TERM_DF = 3
    _TERM = re.compile(r"^[a-z][a-z0-9+#.-]{2,}$")

    def _on_topic(self, query: str, top) -> bool:
        """The best result shares at least one of the query's topic words (not just "how", "best", "fix")."""
        kws = content_keywords(query, 5, self._df, self.size)
        return not kws or any(k in self._tok[top.doc_idx] for k in kws)

    def _rare_matches(self, query: str, cands) -> np.ndarray:
        rare = [t for t in set(lexical_tokens(query))
                if self._TERM.match(t) and 1 <= self._df.get(t, 0) <= self.RARE_TERM_DF]
        if not rare:
            return np.zeros(len(cands))
        return np.array([sum(t in self._tok[c.doc_idx] for t in rare) for c in cands], dtype=float)

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, rows: list[Row], siamese_ids: list[int], ranker_ids: list[int], siamese_epochs: int = 20,
              backend: str = "hashing", sbert_model: str | None = None, ranker_params: dict | None = None,
              candidate_limit: int = 50, use_dense: bool = True, verbose: bool = False,
              include_self: bool | float = 1 / 3) -> "SearchPipeline":
        """Siamese is trained on `siamese_ids`; LambdaMART on queries from the disjoint `ranker_ids`
        so its siamese feature is out-of-sample (no leakage). The whole dataset is indexed."""
        questions = rows_to_questions(rows)
        texts = [rows[i].question_title for i in siamese_ids]
        sub_bm = BM25Index(texts)
        local = [Row(str(k), t, duplicate_group=rows[i].duplicate_group) for k, (i, t) in enumerate(zip(siamese_ids, texts))]
        negs = hard_negatives(local, sub_bm, n=3)
        from ai_engine.semantic.torch_models import HashingSiamese, SbertSiamese
        enc = HashingSiamese() if backend == "hashing" else SbertSiamese(sbert_model)
        enc.fit(texts, [rows[i].duplicate_group for i in siamese_ids], epochs=siamese_epochs,
                hard_negatives=negs, verbose=verbose)
        p = cls(enc, None, candidate_limit, use_dense)
        p.index(questions)
        X, y, g = p.training_matrix(ranker_ids, include_self)
        p.ranker = LambdaMART(**(ranker_params or {})).fit(X, y, g)
        p.version = p.encoder.version = time.strftime("%Y%m%d-%H%M%S")
        return p

    def training_matrix(self, query_ids: list[int], include_self: bool | float = True):
        """include_self: keep the query's own question as a grade-3 candidate so the ranker sees
        what an exact/near-exact match looks like (users often search for a question that exists)."""
        X, y, groups = [], [], []
        every = 0 if not include_self else (1 if include_self is True else max(1, round(1 / include_self)))
        for n, qi in enumerate(query_ids):
            q = self.qs[self.pos[qi]]
            keep_self = every and n % every == 0
            feats, cands = self.features(q.title, None if keep_self else {q.id})
            if not cands:
                continue
            X.append(feats)
            y += [grade(q, self.qs[c.doc_idx]) for c in cands]
            groups.append(len(cands))
        return np.vstack(X), np.array(y), groups

    # ------------------------------------------------------------------ persistence
    def save(self, d, metrics: dict | None = None) -> str:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        self.encoder.save(d)
        self.ranker.save(d)
        h = hashlib.sha256()
        for f in sorted(d.glob("*.pt")) + sorted(d.glob("*.txt")):
            h.update(f.read_bytes())
        meta = {"version": self.version, "checksum": h.hexdigest()[:12], "backend": self.encoder.kind,
                "features": FEATURES, "candidate_limit": self.candidate_limit, "use_dense": self.use_dense,
                "metrics": metrics or {}}
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.version

    @classmethod
    def load(cls, d) -> "SearchPipeline":
        d = Path(d)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta["features"] != FEATURES:
            raise RuntimeError("Model bundle was trained with a different feature set; retrain it")
        if meta["backend"].startswith("onnx-"):
            from ai_engine.semantic.onnx_runtime import load_encoder   # no PyTorch at inference
            enc = load_encoder(d, meta)
        else:
            from ai_engine.semantic.torch_models import HashingSiamese, SbertSiamese
            enc = HashingSiamese.load(d) if meta["backend"] == "hashing" else SbertSiamese.load(d)
        return cls(enc, LambdaMART.load(d), meta["candidate_limit"], meta["use_dense"], meta["version"])
