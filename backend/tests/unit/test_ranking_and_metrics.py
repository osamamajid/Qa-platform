from pathlib import Path

import numpy as np
import pytest

from ai_engine.data import load_dataset, make_group_folds
from ai_engine.evaluation.metrics import ndcg_at, mrr, map_at, precision_at, recall_at, hit_rate_at
from ai_engine.inference import SearchPipeline, IndexedQuestion
from ai_engine.ranking import FEATURES

DEMO = Path(__file__).resolve().parents[3] / "data/raw/demo_topics.json"


def test_metrics_hand_computed():
    assert ndcg_at([3, 2, 0], [3, 2, 0], 3) == pytest.approx(1.0)
    assert ndcg_at([0, 3], [3, 0], 2) == pytest.approx((7 / np.log2(3)) / 7)
    assert mrr([[0, 0, 1]]) == pytest.approx(1 / 3)
    assert map_at([1, 0, 1], total_relevant=2, k=3) == pytest.approx((1 + 2 / 3) / 2)
    assert precision_at([1, 0, 1, 0], 2) == 0.5
    assert recall_at([1, 0, 1], total_relevant=4, k=3) == 0.5
    assert hit_rate_at([0, 0, 1], 2) == 0 and hit_rate_at([0, 0, 1], 3) == 1


def _iq(r, i):
    return IndexedQuestion(id=i, title=r.question_title, body=r.question_body, answer_text=r.answer_text,
                           category=r.category, tags=r.tags, language=r.language)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    rows = load_dataset(DEMO)
    folds = make_group_folds(rows, n_folds=5, seed=0)
    sia_ids = [i for f in folds[2:] for i in f]
    rank_ids, test_ids = folds[1], folds[0]
    p = SearchPipeline.train(rows, siamese_ids=sia_ids, ranker_ids=rank_ids)
    d = tmp_path_factory.mktemp("bundle")
    p.save(d)
    return rows, p, test_ids, d


def test_feature_matrix_shape_and_train_infer_consistency(trained):
    rows, p, test_ids, _ = trained
    q = rows[test_ids[0]].question_title
    X1, c1 = p.features(q)
    X2, c2 = p.features(q)
    assert X1.shape == (len(c1), len(FEATURES)) and np.allclose(X1, X2)


def test_ranker_beats_lexical_on_held_out(trained):
    rows, p, test_ids, _ = trained
    def avg(stage):
        out = []
        for qi in test_ids:
            res = p.search(rows[qi].question_title, top_k=10, exclude_ids={qi}, stage=stage)
            rels = [3 if rows[h.question_id].duplicate_group == rows[qi].duplicate_group else 0 for h in res.results]
            ideal = [3] * sum(1 for r in rows if r.duplicate_group == rows[qi].duplicate_group and r is not rows[qi])
            out.append(ndcg_at(rels, ideal, 10))
        return np.mean(out)
    assert avg("full") >= avg("lexical")


def test_saved_bundle_reloads_same_scores(trained):
    rows, p, test_ids, d = trained
    p2 = SearchPipeline.load(d)
    p2.index([_iq(r, i) for i, r in enumerate(rows)])
    q = rows[test_ids[1]].question_title
    a = [(h.question_id, round(h.ranking_score, 5)) for h in p.search(q).results]
    b = [(h.question_id, round(h.ranking_score, 5)) for h in p2.search(q).results]
    assert a == b


@pytest.mark.parametrize("n", [0, 1, 3])
def test_pipeline_tiny_corpus(trained, n):
    rows, p, _, d = trained
    p2 = SearchPipeline.load(d)
    p2.index([_iq(r, i) for i, r in enumerate(rows[:n])])
    out = p2.search("كيف احمي السيرفر")
    assert len(out.results) <= n and out.total_candidates <= n


def test_results_are_ranked_and_scored(trained):
    rows, p, _, _ = trained
    out = p.search("كيف استطيع اكتشاف الثغرات والاختراقات في الشبكة")
    assert [h.rank for h in out.results] == list(range(1, len(out.results) + 1))
    s = [h.ranking_score for h in out.results]
    assert s == sorted(s, reverse=True)
    assert all(-1.0001 <= h.semantic_score <= 1.0001 for h in out.results)


def test_exact_existing_question_ranks_first(trained):
    rows, p, _, _ = trained
    misses = []
    for i in range(0, len(rows), 9):
        top = p.search(rows[i].question_title, top_k=3).results
        if top[0].question_id != i:
            misses.append(rows[i].question_title)
    assert not misses, misses


def test_monotone_more_similarity_never_lowers_score(trained):
    from ai_engine.ranking import FEATURES, MONOTONE
    _, p, _, _ = trained
    X, _ = p.features("كيف احمي السيرفر من هجمات DDoS")
    base = p.ranker.predict(X)
    for f, sign in MONOTONE.items():
        X2 = X.copy()
        k = FEATURES.index(f)
        X2[:, k] = X2[:, k] + (1.0 if sign > 0 else -1.0)
        assert (p.ranker.predict(X2) >= base - 1e-9).all(), f
