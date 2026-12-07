"""Stage 4-5: feature engineering and LightGBM LambdaMART learning-to-rank."""
from pathlib import Path

import lightgbm as lgb
import numpy as np

FEATURES = [
    "bm25", "bm25_rank", "tfidf", "tfidf_rank", "dense", "dense_rank", "rrf", "in_both_lexical",
    "siamese", "siamese_rank", "title_word_cos", "title_char_cos", "answer_sim",
    "word_jaccard", "char3_jaccard", "keyword_match", "q_len", "len_ratio", "lang_match",
    "category_match", "tag_overlap", "answer_count", "has_accepted", "votes", "historical_ctr",
]

# Domain prior: more similarity must never lower relevance (+1); a worse retrieval rank never raises it (-1).
# Without this, trees trained with the query's own question excluded put exact matches at the bottom
# (they never saw such extreme feature values and extrapolated from hard negatives).
MONOTONE = {"bm25": 1, "bm25_rank": -1, "tfidf": 1, "tfidf_rank": -1, "dense": 1, "dense_rank": -1, "rrf": 1,
            "in_both_lexical": 1, "siamese": 1, "siamese_rank": -1, "title_word_cos": 1, "title_char_cos": 1,
            "answer_sim": 1, "word_jaccard": 1, "char3_jaccard": 1, "keyword_match": 1, "tag_overlap": 1,
            "has_accepted": 1, "historical_ctr": 1, "category_match": 1, "lang_match": 1}

DEFAULT_PARAMS = dict(monotone_constraints=[MONOTONE.get(f, 0) for f in FEATURES],
                      monotone_constraints_method="advanced",objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=15,
                      min_child_samples=5, subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
                      label_gain=[0, 1, 3, 7], lambdarank_truncation_level=20, random_state=0, verbose=-1)


class LambdaMART:
    def __init__(self, **params):
        self.params = {**DEFAULT_PARAMS, **params}
        self.booster: lgb.Booster | None = None

    def fit(self, X, y, groups, eval_set=None, feature_names: list[str] | None = None):
        """X: (n_pairs, n_features); y: grades 0-3; groups: candidates per query (in order)."""
        params = dict(self.params)
        if feature_names is not None:  # ablation on a feature subset: keep constraints aligned
            params["monotone_constraints"] = [MONOTONE.get(f, 0) for f in feature_names]
        m = lgb.LGBMRanker(**params)
        kw = {}
        if eval_set:
            Xv, yv, gv = eval_set
            kw = dict(eval_set=[(Xv, yv)], eval_group=[gv], eval_at=[10])
        m.fit(np.asarray(X), np.asarray(y), group=groups, **kw)
        self.booster = m.booster_
        return self

    def predict(self, X) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("LambdaMART model is not trained or loaded")
        return self.booster.predict(np.asarray(X))

    def feature_importance(self) -> dict[str, float]:
        g = self.booster.feature_importance(importance_type="gain")
        return dict(sorted(zip(FEATURES, map(float, g)), key=lambda x: -x[1]))

    def save(self, d):
        self.booster.save_model(str(Path(d) / "lambdamart.txt"))

    @classmethod
    def load(cls, d):
        m = cls()
        m.booster = lgb.Booster(model_file=str(Path(d) / "lambdamart.txt"))
        return m
