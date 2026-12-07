"""Train a production model bundle (Siamese + LambdaMART) and register it as a CANDIDATE.

    python scripts/train.py --data ../data/raw/demo_topics.json --out ../models/bundles
    # optional: --backend sbert --sbert-model sentence-transformers/paraphrase-multilingual-mpnet-base-v2

Duplicate groups are split 60/20/20: Siamese trains on 60%, LambdaMART on 20% (out-of-sample semantic
scores), and the last 20% is a held-out test whose NDCG@10/MRR are stored with the bundle. Activation
requires these held-out metrics.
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


def heldout_metrics(p: SearchPipeline, test_ids: list[int]) -> dict:
    from ai_engine.evaluation.metrics import mrr, ndcg_at
    from ai_engine.inference import grade
    nd, bins = [], []
    for qi in test_ids:
        q = p.qs[p.pos[qi]]
        if sum(1 for c in p.qs if c.group == q.group) < 2:
            continue
        res = p.search(q.title, top_k=10, exclude_ids={q.id}).results
        g = [grade(q, p.qs[p.pos[h.question_id]]) for h in res]
        nd.append(ndcg_at(g, [grade(q, c) for c in p.qs if c.id != q.id], 10))
        bins.append([x == 3 for x in g])
    return {"queries": len(nd), "NDCG@10": float(sum(nd) / len(nd)) if nd else None,
            "MRR": mrr(bins) if bins else None, "split": "20% of duplicate groups never seen in training"}


def train_rows(rows, backend="hashing", sbert_model=None, epochs=20, verbose=False):
    if len({r.duplicate_group for r in rows}) < 5:
        raise ValueError("need at least 5 duplicate groups to train and hold out a test split")
    folds = make_group_folds(rows, n_folds=5, seed=0)
    p = SearchPipeline.train(rows, [i for f in folds[:3] for i in f], folds[3], siamese_epochs=epochs,
                             backend=backend, sbert_model=sbert_model, verbose=verbose)
    return p, heldout_metrics(p, folds[4])


def train_bundle(data: str, out_root: str, backend="hashing", sbert_model=None, epochs=20, log=print,
                 extra_data: list[str] | None = None) -> dict:
    rows = load_dataset(data)
    for extra in extra_data or []:   # e.g. NSURL-2019 pairs → more paraphrase examples for the Siamese
        rows += load_dataset(extra)
    rows, stats = clean(rows)
    p, holdout = train_rows(rows, backend, sbert_model, epochs, verbose=log is print)
    imp = p.ranker.feature_importance()
    out = Path(out_root) / p.version
    metrics = {"dataset": " + ".join([Path(data).name] + [Path(x).name for x in extra_data or []]), "dataset_version": dataset_version(data), **stats,
               "siamese_backend": backend, "holdout": holdout, "top_features": dict(list(imp.items())[:8])}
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
    ap.add_argument("--extra-data", action="append", default=[], help="more training files (repeatable)")
    a = ap.parse_args()
    r = train_bundle(a.data, a.out, a.backend, a.sbert_model, a.epochs, extra_data=a.extra_data)
    print(json.dumps(r, ensure_ascii=False, indent=2))
