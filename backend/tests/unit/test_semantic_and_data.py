import json
from pathlib import Path

import numpy as np
import pytest

from ai_engine.data import load_dataset, make_group_folds, positive_pairs, hard_negatives, DatasetError
from ai_engine.retrieval import BM25Index
from ai_engine.semantic import HashingSiamese, EmbeddingCache, SbertSiamese

DEMO = Path(__file__).resolve().parents[3] / "data/raw/demo_topics.json"


@pytest.fixture(scope="module")
def rows():
    return load_dataset(DEMO)


def test_folds_have_no_group_leakage(rows):
    folds = make_group_folds(rows, n_folds=5, seed=0)
    seen = {}
    for f, ids in enumerate(folds):
        for i in ids:
            g = rows[i].duplicate_group
            assert seen.setdefault(g, f) == f
    assert sum(len(f) for f in folds) == len(rows)


def test_hard_negatives_never_share_group(rows):
    idx = BM25Index([r.question_title for r in rows])
    for a, n in hard_negatives(rows, idx, n=3)[:60]:
        assert rows[a].duplicate_group != rows[n].duplicate_group


def test_positive_pairs_share_group(rows):
    for a, b in positive_pairs(rows):
        assert rows[a].duplicate_group == rows[b].duplicate_group and a != b


def test_importer_reports_missing_title(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps({"question_title": "ok", "answer_text": "a"}) + "\n" +
                 json.dumps({"answer_text": "no title"}) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="line 2"):
        load_dataset(p)


def test_identical_texts_cosine_one():
    m = HashingSiamese(seed=0)
    v = m.encode(["كيف احمي السيرفر", "كيف احمي السيرفر"])
    assert float(v[0] @ v[1]) > 0.999 and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)


def _gap(model, rows, val):
    E = model.encode([rows[i].question_title for i in val])
    S = E @ E.T
    same = np.array([[rows[a].duplicate_group == rows[b].duplicate_group and a != b for b in val] for a in val])
    diff = np.array([[rows[a].duplicate_group != rows[b].duplicate_group for b in val] for a in val])
    return S[same].mean() - S[diff].mean()


def test_training_improves_separation_on_unseen_groups(rows):
    folds = make_group_folds(rows, n_folds=5, seed=0)
    train = [i for f in folds[1:] for i in f]
    val = folds[0]
    trained = HashingSiamese(seed=0).fit([rows[i].question_title for i in train],
                                         [rows[i].duplicate_group for i in train])
    assert trained.history[-1] < trained.history[0]          # loss went down
    assert _gap(trained, rows, val) > _gap(HashingSiamese(seed=0), rows, val) + 0.02


def test_embedding_cache_skips_encode(tmp_path):
    calls = {"n": 0}

    class Enc:
        version = "v1"
        def encode(self, texts):
            calls["n"] += len(texts)
            return np.ones((len(texts), 4), dtype=np.float32) / 2

    cache = EmbeddingCache(tmp_path / "emb.npz")
    cache.get_or_encode(Enc(), {1: "a", 2: "b"})
    cache.get_or_encode(Enc(), {1: "a", 2: "b", 3: "c"})
    assert calls["n"] == 3


def test_sbert_unavailable_gives_clear_error():
    with pytest.raises(RuntimeError, match="sentence-transformers|download"):
        SbertSiamese("org/model-that-does-not-exist-xyz").encode(["x"])
