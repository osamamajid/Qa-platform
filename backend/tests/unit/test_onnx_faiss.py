"""FAISS dense index, ONNX (float + INT8) Siamese encoders, transformer backend, PyTorch-free inference."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ai_engine.data import load_dataset, make_group_folds

ROOT = Path(__file__).resolve().parents[3]
DEMO = ROOT / "data/raw/demo_topics.json"
TEXTS = [r.question_title for r in load_dataset(DEMO)]


# ---------------------------------------------------------------- FAISS
def test_faiss_matches_exact_numpy():
    from ai_engine.retrieval import FaissIndex
    rng = np.random.default_rng(0)
    E = rng.normal(size=(300, 32)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    q = E[7] + 0.1 * rng.normal(size=32).astype(np.float32)
    q /= np.linalg.norm(q)
    hits = FaissIndex(E).search(q, 10)
    exact = np.argsort(-(E @ q))[:10]
    assert [h.doc_idx for h in hits] == list(exact) and hits[0].source == "dense"
    assert np.allclose(FaissIndex(E).score_ids(q, [3, 7]), E[[3, 7]] @ q, atol=1e-5)


def test_faiss_empty_and_k_larger_than_n():
    from ai_engine.retrieval import FaissIndex
    assert FaissIndex(np.zeros((0, 8), np.float32)).search(np.ones(8, np.float32), 5) == []
    assert len(FaissIndex(np.eye(3, dtype=np.float32)).search(np.ones(3, np.float32), 50)) == 3


# ---------------------------------------------------------------- hashing Siamese → ONNX
@pytest.fixture(scope="module")
def hashing_model():
    from ai_engine.semantic import HashingSiamese
    rows = load_dataset(DEMO)
    return HashingSiamese(seed=0).fit([r.question_title for r in rows], [r.duplicate_group for r in rows], epochs=5)


def test_hashing_onnx_float_matches_pytorch(hashing_model, tmp_path):
    from ai_engine.semantic.onnx_export import export_hashing
    from ai_engine.semantic.onnx_runtime import OnnxHashingEncoder
    export_hashing(hashing_model, tmp_path, quantize=False)
    a, b = hashing_model.encode(TEXTS[:20]), OnnxHashingEncoder(tmp_path / "encoder.onnx").encode(TEXTS[:20])
    assert np.min(np.sum(a * b, axis=1)) > 0.9999


def test_hashing_onnx_int8_close_and_smaller(hashing_model, tmp_path):
    from ai_engine.semantic.onnx_export import export_hashing
    from ai_engine.semantic.onnx_runtime import OnnxHashingEncoder
    export_hashing(hashing_model, tmp_path, quantize=True)
    f32, i8 = tmp_path / "encoder.onnx", tmp_path / "encoder.int8.onnx"
    assert i8.stat().st_size < 0.4 * f32.stat().st_size
    a, b = OnnxHashingEncoder(f32).encode(TEXTS), OnnxHashingEncoder(i8).encode(TEXTS)
    assert np.mean(np.sum(a * b, axis=1)) > 0.99


# ---------------------------------------------------------------- transformer (MiniLM-style) → ONNX
@pytest.fixture(scope="module")
def tiny_st(tmp_path_factory):
    """A tiny BERT sentence-transformer built offline: same code path as paraphrase-multilingual-MiniLM-L12-v2."""
    from tests.tiny_transformer import build_tiny_sentence_transformer
    return build_tiny_sentence_transformer(tmp_path_factory.mktemp("tiny_st"), TEXTS)


def test_transformer_onnx_matches_sentence_transformers(tiny_st, tmp_path):
    from ai_engine.semantic import SbertSiamese
    from ai_engine.semantic.onnx_export import export_transformer
    from ai_engine.semantic.onnx_runtime import OnnxTransformerEncoder
    export_transformer(tiny_st, tmp_path, max_len=64, quantize=True)
    texts = TEXTS[:15] + ["كَيْفَ أَحْمِي السـيـرفر؟"]        # diacritics + tatweel: same light normalization both sides
    ref = SbertSiamese(str(tiny_st)).encode(texts)
    got = OnnxTransformerEncoder(tmp_path, file="encoder.onnx").encode(texts)
    assert np.min(np.sum(ref * got, axis=1)) > 0.999
    q8 = OnnxTransformerEncoder(tmp_path, file="encoder.int8.onnx").encode(texts)
    assert np.mean(np.sum(ref * q8, axis=1)) > 0.97


def test_transformer_truncates_long_text_and_caches_queries(tiny_st, tmp_path):
    from ai_engine.semantic.onnx_export import export_transformer
    from ai_engine.semantic.onnx_runtime import OnnxTransformerEncoder
    export_transformer(tiny_st, tmp_path, max_len=32, quantize=False)
    enc = OnnxTransformerEncoder(tmp_path, file="encoder.onnx")
    v = enc.encode(["كلمة " * 500])
    assert v.shape[0] == 1 and abs(np.linalg.norm(v[0]) - 1) < 1e-4
    enc.encode_query("كيف احمي السيرفر"); enc.encode_query("كيف احمي السيرفر")
    assert enc.cache_info().hits == 1


def test_sbert_finetune_offline(tiny_st):
    from ai_engine.semantic import SbertSiamese
    rows = load_dataset(DEMO)
    m = SbertSiamese(str(tiny_st)).fit([r.question_title for r in rows[:40]], [r.duplicate_group for r in rows[:40]],
                                       epochs=1, batch=8)
    assert m.encode(["كيف احمي السيرفر"]).shape[0] == 1


# ---------------------------------------------------------------- bundles: export + PyTorch-free load
def test_onnx_bundle_ranks_like_pytorch_bundle(tmp_path):
    from ai_engine.inference import SearchPipeline, rows_to_questions
    from ai_engine.semantic.onnx_export import export_bundle
    rows = load_dataset(DEMO)
    f = make_group_folds(rows, 5, 0)
    p = SearchPipeline.train(rows, [i for x in f[:3] for i in x], f[3])
    p.save(tmp_path / "torch")
    export_bundle(tmp_path / "torch", tmp_path / "onnx", quantize=False)
    o = SearchPipeline.load(tmp_path / "onnx")
    assert o.encoder.kind == "onnx-hashing"
    o.index(rows_to_questions(rows))
    for i in range(0, len(rows), 13):
        a = [h.question_id for h in p.search(rows[i].question_title).results]
        b = [h.question_id for h in o.search(rows[i].question_title).results]
        assert a == b


def test_onnx_bundle_inference_does_not_import_torch(tmp_path):
    from ai_engine.inference import SearchPipeline
    from ai_engine.semantic.onnx_export import export_bundle
    rows = load_dataset(DEMO)
    f = make_group_folds(rows, 5, 0)
    SearchPipeline.train(rows, [i for x in f[:3] for i in x], f[3]).save(tmp_path / "torch")
    export_bundle(tmp_path / "torch", tmp_path / "onnx", quantize=True)
    code = (f"import sys; sys.path.insert(0, {str(ROOT / 'backend')!r})\n"
            "from ai_engine.data import load_dataset\nfrom ai_engine.inference import SearchPipeline, rows_to_questions\n"
            f"p = SearchPipeline.load({str(tmp_path / 'onnx')!r}); p.index(rows_to_questions(load_dataset({str(DEMO)!r})))\n"
            "r = p.search('كيف احمي السيرفر من DDoS').results; assert r\n"
            "assert 'torch' not in sys.modules, 'torch was imported'\nprint('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-800:]


def test_encoders_receive_raw_text_for_documents_and_queries():
    """Each encoder applies its own normalization; the pipeline must not pre-normalize (alef, case…)."""
    from ai_engine.inference import IndexedQuestion, SearchPipeline
    seen = []

    class Spy:
        kind = "spy"
        def encode(self, texts):
            seen.extend(texts)
            return np.ones((len(texts), 4), np.float32) / 2
    p = SearchPipeline(Spy(), None)
    p.index([IndexedQuestion(1, "كيف أحمي SSH؟", "التفاصيل")])
    p.search("إعداد Firewall")
    assert "كيف أحمي SSH؟ التفاصيل" in seen and "إعداد Firewall" in seen
