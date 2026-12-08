"""Stage 2: candidate retrieval — BM25, TF-IDF, optional dense index, and fusion."""
from dataclasses import dataclass, field

import numpy as np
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
    """Okapi BM25 precomputed as a sparse doc×term weight matrix: a query is one sparse mat-vec.
    Scores are identical to rank_bm25.BM25Okapi (k1=1.5, b=0.75, epsilon=0.25 floor for negative idf)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        from scipy.sparse import csr_matrix
        self.n = len(docs)
        self.vocab: dict[str, int] = {}
        rows, cols, vals, dl = [], [], [], []
        for d, text in enumerate(docs):
            toks = lexical_tokens(text) or ["∅"]
            dl.append(len(toks))
            counts: dict[int, int] = {}
            for t in toks:
                j = self.vocab.setdefault(t, len(self.vocab))
                counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                rows.append(d); cols.append(j); vals.append(c)
        self.W = None
        if not self.n:
            return
        tf = csr_matrix((np.asarray(vals, float), (rows, cols)), shape=(self.n, len(self.vocab)))
        df = np.bincount(np.asarray(cols), minlength=len(self.vocab))
        idf = np.log(self.n - df + 0.5) - np.log(df + 0.5)
        idf[idf < 0] = epsilon * idf.mean()
        dl = np.asarray(dl, float)
        norm = k1 * (1 - b + b * dl / dl.mean())
        tf = tf.tocoo()
        w = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + norm[tf.row])
        self.W = csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)

    def scores(self, query: str) -> np.ndarray:
        toks = lexical_tokens(query)
        if self.W is None or not toks:
            return np.zeros(self.n)
        q = np.zeros(len(self.vocab))
        for t in toks:                       # repeated query words count again, as in rank_bm25
            j = self.vocab.get(t)
            if j is not None:
                q[j] += 1
        return self.W @ q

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


class FaissIndex:
    """Cosine search with FAISS over L2-normalized embeddings (inner product).
    Exact IndexFlatIP below `hnsw_from` vectors; approximate HNSW above it (millions of questions)."""

    def __init__(self, embeddings: np.ndarray, hnsw_from: int = 200_000):
        import faiss
        self.E = np.ascontiguousarray(embeddings, dtype=np.float32)
        n, d = self.E.shape if self.E.ndim == 2 else (0, 1)
        if n and n >= hnsw_from:
            self.index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = 128
        else:
            self.index = faiss.IndexFlatIP(max(d, 1))
        if n:
            self.index.add(self.E)

    def search(self, qvec: np.ndarray, k: int) -> list[Hit]:
        n = self.index.ntotal
        if not n:
            return []
        D, I = self.index.search(np.ascontiguousarray(qvec, dtype=np.float32)[None, :], min(k, n))
        return [Hit(int(i), float(s), r + 1, "dense") for r, (i, s) in enumerate(zip(I[0], D[0])) if i >= 0]

    def score_ids(self, qvec: np.ndarray, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        return self.E[idx] @ qvec if len(idx) else np.zeros(0, np.float32)

    def scores(self, qvec: np.ndarray) -> np.ndarray:  # full corpus (evaluation only)
        return self.E @ qvec if len(self.E) else np.zeros(0)


DenseIndex = FaissIndex  # backwards-compatible name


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
