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

DEFAULT_PARAMS = dict(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=15,
                      min_child_samples=5, subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
                      label_gain=[0, 1, 3, 7], lambdarank_truncation_level=20, random_state=0, verbose=-1)


class LambdaMART:
    def __init__(self, **params):
        self.params = {**DEFAULT_PARAMS, **params}
        self.booster: lgb.Booster | None = None

    def fit(self, X, y, groups, eval_set=None):
        """X: (n_pairs, n_features); y: grades 0-3; groups: candidates per query (in order)."""
        m = lgb.LGBMRanker(**self.params)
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
