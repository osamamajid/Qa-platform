"""خط البحث الكامل:
سؤال المستخدم → BM25+TF-IDF (أفضل 50) → Siamese (تشابه دلالي) → LightGBM LambdaMART (إعادة ترتيب) → أفضل 10.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .retrieval import HybridRetriever
from .siamese import SiameseModel
from .text import tokenize, char_ngrams

FEATURES = ["bm25", "bm25_norm", "tfidf_word", "tfidf_char", "tfidf_answer", "hybrid",
            "hybrid_rank", "siamese", "siamese_rank", "word_jaccard", "char_jaccard",
            "len_ratio", "tag_match"]


@dataclass
class Question:
    id: int
    topic: int
    category: str
    tags: list[str]
    question: str
    answer: str


def load_questions(path) -> list[Question]:
    topics = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for t_id, t in enumerate(topics):
        for q in t["questions"]:
            out.append(Question(len(out), t_id, t["category"], t["tags"], q, t["answer"]))
    return out


def relevance(a: Question, b: Question) -> int:
    """2 = نفس المشكلة (سؤال مكرر)، 1 = نفس التصنيف، 0 = غير متعلق."""
    return 2 if a.topic == b.topic else (1 if a.category == b.category else 0)


class QAEngine:
    def __init__(self, corpus: list[Question], k_candidates: int = 50):
        self.corpus = corpus
        self.k = k_candidates
        self.retriever = HybridRetriever([q.question for q in corpus], [q.answer for q in corpus])
        self.siamese = SiameseModel()
        self.ranker: lgb.LGBMRanker | None = None
        self._tok = [set(tokenize(q.question)) for q in corpus]
        self._chr = [char_ngrams(q.question) for q in corpus]

    # ---------- التدريب ----------
    def fit_siamese(self, train_ids: list[int], **kw):
        self.siamese.fit([self.corpus[i].question for i in train_ids],
                         [self.corpus[i].topic for i in train_ids], **kw)
        self._emb = self.siamese.encode([q.question for q in self.corpus])

    def fit_ranker(self, query_ids: list[int]):
        X, y, groups = [], [], []
        for qi in query_ids:
            q = self.corpus[qi]
            feats, cand = self._features(q.question, exclude=qi)
            X.append(feats)
            y += [relevance(q, self.corpus[c]) for c in cand]
            groups.append(len(cand))
        self.ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05,
                                     num_leaves=15, min_child_samples=5, subsample=0.9,
                                     colsample_bytree=0.9, label_gain=[0, 1, 3],
                                     lambdarank_truncation_level=20, verbose=-1, random_state=0)
        self.ranker.fit(np.vstack(X), np.array(y), group=groups)

    # ---------- الميزات ----------
    def _features(self, query: str, exclude: int | None = None):
        cand, s = self.retriever.top_k(query, self.k, exclude)
        qv = self.siamese.encode([query])[0]
        sia = self._emb[cand] @ qv
        qt, qc = set(tokenize(query)), char_ngrams(query)
        qn = query.lower()
        rows = []
        sia_rank = np.argsort(np.argsort(-sia))
        for r, c in enumerate(cand):
            ct, cc = self._tok[c], self._chr[c]
            rows.append([
                s["bm25"][c], s["bm25_norm"][c], s["tfidf_word"][c], s["tfidf_char"][c],
                s["tfidf_answer"][c], s["hybrid"][c], r, sia[r], sia_rank[r],
                len(qt & ct) / max(1, len(qt | ct)), len(qc & cc) / max(1, len(qc | cc)),
                min(len(qt), len(ct)) / max(1, len(qt), len(ct)),
                sum(t.lower() in qn for t in self.corpus[c].tags),
            ])
        return np.array(rows, dtype=float), cand

    # ---------- البحث ----------
    def search(self, query: str, top_n: int = 10, exclude: int | None = None, stage: str = "full"):
        feats, cand = self._features(query, exclude)
        if stage == "hybrid":
            score = feats[:, FEATURES.index("hybrid")]
        elif stage == "siamese":
            score = feats[:, FEATURES.index("siamese")]
        else:
            score = self.ranker.predict(feats)
        order = np.argsort(-score)[:top_n]
        res = []
        for o in order:
            q = self.corpus[cand[o]]
            res.append({"id": q.id, "question": q.question, "answer": q.answer,
                        "category": q.category, "tags": q.tags, "topic": q.topic,
                        "final_score": round(float(score[o]), 4),
                        "hybrid": round(float(feats[o, 5]), 4),
                        "hybrid_rank": int(feats[o, 6]) + 1,
                        "siamese": round(float(feats[o, 7]), 4)})
        return res

    # ---------- الحفظ ----------
    def save(self, d):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        self.siamese.save(d / "siamese.pt")
        self.ranker.booster_.save_model(str(d / "lambdamart.txt"))

    def load(self, d):
        d = Path(d)
        self.siamese.load(d / "siamese.pt")
        self._emb = self.siamese.encode([q.question for q in self.corpus])
        booster = lgb.Booster(model_file=str(d / "lambdamart.txt"))
        self.ranker = type("R", (), {"predict": lambda _s, X: booster.predict(X)})()
        return self
