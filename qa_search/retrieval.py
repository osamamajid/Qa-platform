"""المرحلة 1: استرجاع المرشحين بدمج BM25 مع TF-IDF (كلمات + مقاطع حروف)."""
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2

from .text import tokenize, normalize


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


class HybridRetriever:
    def __init__(self, docs: list[str], answers: list[str], w_bm25: float = 0.4):
        self.w_bm25 = w_bm25
        self.bm25 = BM25Okapi([tokenize(d) or ["_"] for d in docs])
        # TF-IDF على الكلمات (بعد التجذيع) وعلى مقاطع الحروف لتحمّل اختلاف الصيغ العربية
        self.tf_word = TfidfVectorizer(analyzer=lambda s: tokenize(s), sublinear_tf=True)
        self.tf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                       preprocessor=normalize, sublinear_tf=True)
        self.Xw = self.tf_word.fit_transform(docs)
        self.Xc = self.tf_char.fit_transform(docs)
        # نفس مجال الكلمات لمطابقة السؤال مع نص الجواب (ميزة إضافية للمرتِّب)
        self.Xa = l2(self.tf_word.transform(answers))

    def score_all(self, query: str) -> dict[str, np.ndarray]:
        bm = np.asarray(self.bm25.get_scores(tokenize(query) or ["_"]), dtype=float)
        tw = (self.Xw @ self.tf_word.transform([query]).T).toarray().ravel()
        tc = (self.Xc @ self.tf_char.transform([query]).T).toarray().ravel()
        ta = (self.Xa @ l2(self.tf_word.transform([query])).T).toarray().ravel()
        tfidf = 0.5 * tw + 0.5 * tc
        hybrid = self.w_bm25 * _minmax(bm) + (1 - self.w_bm25) * tfidf
        return {"bm25": bm, "bm25_norm": _minmax(bm), "tfidf_word": tw,
                "tfidf_char": tc, "tfidf_answer": ta, "hybrid": hybrid}

    def top_k(self, query: str, k: int = 50, exclude: int | None = None):
        s = self.score_all(query)
        h = s["hybrid"].copy()
        if exclude is not None:
            h[exclude] = -np.inf
        idx = np.argsort(-h)[:k]
        return idx, s
