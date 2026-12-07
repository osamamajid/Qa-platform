"""Stage 2: candidate retrieval — BM25, TF-IDF, optional dense index, and fusion."""
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from ai_engine.preprocessing import lexical_tokens, normalize


@dataclass(frozen=True)
class Hit:
    doc_idx: int
    score: float
    rank: int
    source: str


@dataclass
class Candidate:
    doc_idx: int
    scores: dict = field(default_factory=dict)
    ranks: dict = field(default_factory=dict)
    fused: float = 0.0


def _top(scores: np.ndarray, k: int, source: str, positive_only: bool = True) -> list[Hit]:
    if scores.size == 0:
        return []
    order = np.argsort(-scores, kind="stable")[:k]
    if positive_only:
        order = [i for i in order if scores[i] > 0]
    return [Hit(int(i), float(scores[i]), r + 1, source) for r, i in enumerate(order)]


class BM25Index:
    def __init__(self, docs: list[str]):
        self.n = len(docs)
        self._bm = BM25Okapi([lexical_tokens(d) or ["∅"] for d in docs]) if docs else None

    def scores(self, query: str) -> np.ndarray:
        toks = lexical_tokens(query)
        if not self._bm or not toks:
            return np.zeros(self.n)
        return np.asarray(self._bm.get_scores(toks), dtype=float)

    def search(self, query: str, k: int) -> list[Hit]:
        return _top(self.scores(query), k, "bm25")


class TfidfIndex:
    """Cosine similarity over word TF-IDF (lexical tokens) ⊕ char 2-4 grams (robust to Arabic morphology)."""

    def __init__(self, docs: list[str]):
        self.n = len(docs)
        self.word = TfidfVectorizer(analyzer=lexical_tokens, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), preprocessor=normalize,
                                    sublinear_tf=True)
        ok = self.n > 0 and any(lexical_tokens(d) for d in docs)
        self.Xw = self.word.fit_transform(docs) if ok else None
        self.Xc = self.char.fit_transform(docs) if ok else None

    def parts(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        if self.Xw is None:
            return np.zeros(self.n), np.zeros(self.n)
        w = (self.Xw @ self.word.transform([query]).T).toarray().ravel()
        c = (self.Xc @ self.char.transform([query]).T).toarray().ravel()
        return w, c

    def scores(self, query: str) -> np.ndarray:
        w, c = self.parts(query)
        return 0.5 * w + 0.5 * c

    def search(self, query: str, k: int) -> list[Hit]:
        return _top(self.scores(query), k, "tfidf")


class DenseIndex:
    """Exact cosine search over L2-normalized embeddings (swap for FAISS/pgvector at millions of rows)."""

    def __init__(self, embeddings: np.ndarray):
        self.E = embeddings

    def scores(self, qvec: np.ndarray) -> np.ndarray:
        return self.E @ qvec if len(self.E) else np.zeros(0)

    def search(self, qvec: np.ndarray, k: int) -> list[Hit]:
        return _top(self.scores(qvec), k, "dense", positive_only=False)


def fuse(lists: list[list[Hit]], limit: int = 50, method: str = "rrf", rrf_k: int = 60) -> list[Candidate]:
    """Merge candidate lists, remove duplicates, keep every source's score and rank.
    method="rrf": sum 1/(k+rank); method="minmax": sum of per-source min-max normalized scores."""
    by_doc: dict[int, Candidate] = {}
    for hits in lists:
        if method == "minmax" and hits:
            lo, hi = min(h.score for h in hits), max(h.score for h in hits)
        for h in hits:
            c = by_doc.setdefault(h.doc_idx, Candidate(h.doc_idx))
            c.scores[h.source] = h.score
            c.ranks[h.source] = h.rank
            c.fused += 1.0 / (rrf_k + h.rank) if method == "rrf" else \
                ((h.score - lo) / (hi - lo) if hi > lo else 1.0)
    return sorted(by_doc.values(), key=lambda c: (-c.fused, c.doc_idx))[:limit]
