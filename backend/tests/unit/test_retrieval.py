from ai_engine.retrieval import BM25Index, TfidfIndex, fuse, Hit

DOCS = ["كيف اضبط الجدار الناري على اوبونتو", "How to fix CORS policy error",
        "طريقة عمل نسخة احتياطية لقاعدة بيانات MySQL", "كيف احمي SSH من التخمين"]


def test_bm25_exact_title_first():
    idx = BM25Index(DOCS)
    assert idx.search("نسخة احتياطية MySQL", 3)[0].doc_idx == 2


def test_tfidf_exact_title_first():
    idx = TfidfIndex(DOCS)
    hits = idx.search("fix CORS error", 3)
    assert hits[0].doc_idx == 1 and hits[0].source == "tfidf" and hits[0].rank == 1


def test_search_k_larger_than_corpus():
    assert len(BM25Index(DOCS).search("SSH", 50)) <= len(DOCS)


def test_empty_corpus():
    assert BM25Index([]).search("x", 10) == [] and TfidfIndex([]).search("x", 10) == []


def test_fuse_dedupes_and_keeps_scores():
    a = [Hit(0, 5.0, 1, "bm25"), Hit(1, 3.0, 2, "bm25")]
    b = [Hit(1, 0.9, 1, "tfidf"), Hit(2, 0.5, 2, "tfidf")]
    cands = fuse([a, b], limit=50)
    ids = [c.doc_idx for c in cands]
    assert sorted(ids) == [0, 1, 2]
    c1 = next(c for c in cands if c.doc_idx == 1)
    assert c1.scores == {"bm25": 3.0, "tfidf": 0.9} and c1.ranks == {"bm25": 2, "tfidf": 1}
    assert ids[0] == 1  # appears in both lists → highest RRF


def test_fuse_rrf_value_and_limit():
    a = [Hit(i, 1.0, i + 1, "bm25") for i in range(10)]
    b = [Hit(0, 1.0, 1, "tfidf")]
    cands = fuse([a, b], limit=4, rrf_k=60)
    assert len(cands) == 4
    assert abs(cands[0].fused - 2 / 61) < 1e-9


def test_sparse_bm25_equals_rank_bm25_exactly():
    import numpy as np
    from rank_bm25 import BM25Okapi
    from ai_engine.data import load_dataset
    from ai_engine.preprocessing import lexical_tokens
    from pathlib import Path
    docs = [r.question_title for r in load_dataset(Path(__file__).resolve().parents[3] / "data/raw/demo_topics.json")]
    ref = BM25Okapi([lexical_tokens(d) or ["∅"] for d in docs])
    idx = BM25Index(docs)
    for q in ["كيف احمي السيرفر من DDoS", "firewall firewall ubuntu", "شبكه شبكه", "unknownword", docs[5]]:
        expect = ref.get_scores(lexical_tokens(q)) if lexical_tokens(q) else np.zeros(len(docs))
        assert np.allclose(idx.scores(q), expect, atol=1e-9), q


def test_scores_computed_once_per_query():
    from unittest.mock import patch
    from ai_engine.inference import IndexedQuestion, SearchPipeline
    from ai_engine.semantic.features import featurize  # noqa: F401
    import numpy as np

    class Enc:
        kind = "x"
        def encode(self, t):
            return np.ones((len(t), 4), np.float32) / 2
    p = SearchPipeline(Enc(), None)
    p.index([IndexedQuestion(i, f"سؤال رقم {i} عن الشبكة") for i in range(30)])
    with patch.object(type(p.bm25), "scores", side_effect=type(p.bm25).scores, autospec=True) as bm:
        p.search("سؤال عن الشبكة")
    assert bm.call_count == 1
