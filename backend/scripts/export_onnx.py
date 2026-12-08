"""Export a trained bundle to ONNX (float and/or INT8) and re-measure it on the SAME held-out split.

    python scripts/export_onnx.py --bundle ../models/bundles/<version> \
        --data ../data/raw/demo_topics.json --extra-data ../data/raw/nsurl2019_q2q.jsonl

Writes <version>-onnx and <version>-onnx-int8 next to the source bundle. Each gets its own held-out
NDCG@10/MRR and latency, so the admin compares and activates by measurement, not by assumption.
The exported bundles run with onnxruntime + FAISS only (no PyTorch).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.data import clean, load_dataset, make_group_folds  # noqa: E402
from ai_engine.inference import SearchPipeline, rows_to_questions  # noqa: E402
from ai_engine.semantic.onnx_export import export_bundle  # noqa: E402
from scripts.train import heldout_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def measure(bundle: Path, rows, test_ids) -> dict:
    p = SearchPipeline.load(bundle)
    t = time.perf_counter()
    p.index(rows_to_questions(rows))
    index_s = time.perf_counter() - t
    h = heldout_metrics(p, test_ids)
    lat = []
    for i in test_ids[:300]:
        t = time.perf_counter()
        p.search(rows[i].question_title, exclude_ids={i})
        lat.append((time.perf_counter() - t) * 1000)
    size = sum(f.stat().st_size for f in bundle.iterdir() if f.suffix in (".onnx", ".pt") and
               (f.name == json.loads((bundle / "meta.json").read_text())["encoder_file"] if "encoder_file" in
                json.loads((bundle / "meta.json").read_text()) else True))
    return {**h, "latency_ms_median": round(statistics.median(lat), 2),
            "latency_ms_p95": round(sorted(lat)[int(len(lat) * .95) - 1], 2),
            "index_seconds": round(index_s, 2), "encoder_mb": round(size / 2**20, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None, help="source bundle dir (default: newest non-ONNX bundle)")
    ap.add_argument("--data", default=str(ROOT / "data/raw/demo_topics.json"))
    ap.add_argument("--extra-data", action="append", default=[])
    ap.add_argument("--max-len", type=int, default=64, help="transformer token limit (Arabic needs more than 24)")
    a = ap.parse_args()
    root = ROOT / "models/bundles"
    src = Path(a.bundle) if a.bundle else max((d for d in root.iterdir() if (d / "meta.json").exists()
                                               and "onnx" not in d.name), key=lambda d: d.name)
    rows = load_dataset(a.data)
    for x in a.extra_data:
        rows += load_dataset(x)
    rows, _ = clean(rows)
    test_ids = make_group_folds(rows, n_folds=5, seed=0)[4]   # identical split to scripts/train.py
    report = {"source": measure(src, rows, test_ids)}
    for quant in (False, True):
        dst = src.parent / (src.name + ("-onnx-int8" if quant else "-onnx"))
        meta = export_bundle(src, dst, quantize=quant, max_len=a.max_len)
        m = measure(dst, rows, test_ids)
        meta["metrics"] = {k: v for k, v in meta["metrics"].items() if k != "holdout_measured_on"}
        meta["metrics"]["holdout"] = {k: m[k] for k in ("queries", "NDCG@10", "MRR", "split")}
        meta["metrics"]["runtime"] = {k: m[k] for k in ("latency_ms_median", "latency_ms_p95", "index_seconds", "encoder_mb")}
        (dst / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        report[dst.name] = m
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
