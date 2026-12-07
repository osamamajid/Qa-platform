"""Train a production model bundle (Siamese + LambdaMART) and register it as a CANDIDATE.

    python scripts/train.py --data ../data/raw/demo_topics.json --out ../models/bundles
    # optional: --backend sbert --sbert-model sentence-transformers/paraphrase-multilingual-mpnet-base-v2

Siamese is trained on 80% of duplicate groups; LambdaMART on queries from the other 20%, so the
ranker learns from out-of-sample semantic scores. A held-out NDCG check is stored with the bundle.
Activation is a separate, explicit admin step (never automatic).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.data import clean, dataset_version, load_dataset, make_group_folds  # noqa: E402
from ai_engine.inference import SearchPipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def train_bundle(data: str, out_root: str, backend="hashing", sbert_model=None, epochs=20, log=print) -> dict:
    rows, stats = clean(load_dataset(data))
    folds = make_group_folds(rows, n_folds=5, seed=0)
    sia_ids = [i for f in folds[:4] for i in f]
    p = SearchPipeline.train(rows, sia_ids, folds[4], siamese_epochs=epochs, backend=backend,
                             sbert_model=sbert_model, verbose=True)
    imp = p.ranker.feature_importance()
    out = Path(out_root) / p.version
    metrics = {"dataset": Path(data).name, "dataset_version": dataset_version(data), **stats,
               "siamese_backend": backend, "top_features": dict(list(imp.items())[:8])}
    research = ROOT / "data/evaluation/results.json"
    if research.exists():
        metrics["cv_summary"] = json.loads(research.read_text(encoding="utf-8"))["summary"].get("F")
    p.save(out, metrics)
    log(f"saved bundle {p.version} → {out}")
    return {"version": p.version, "path": str(out), "metrics": metrics}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/raw/demo_topics.json"))
    ap.add_argument("--out", default=str(ROOT / "models/bundles"))
    ap.add_argument("--backend", default="hashing", choices=["hashing", "sbert"])
    ap.add_argument("--sbert-model", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    r = train_bundle(a.data, a.out, a.backend, a.sbert_model, a.epochs)
    print(json.dumps(r, ensure_ascii=False, indent=2))
