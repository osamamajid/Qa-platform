"""Run experiments A–F + ablation + language breakdown and write docs/research.md.

    python scripts/evaluate.py --data ../data/raw/demo_topics.json --out ../docs/research.md
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.data import clean, load_dataset  # noqa: E402
from ai_engine.evaluation.experiments import run_all, to_markdown  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/raw/demo_topics.json"))
    ap.add_argument("--out", default=str(ROOT / "docs/research.md"))
    ap.add_argument("--json", default=str(ROOT / "data/evaluation/results.json"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--note", default="SYNTHETIC demo set (for demonstration only — not a real benchmark)")
    a = ap.parse_args()
    rows, stats = clean(load_dataset(a.data))
    print("dataset:", stats)
    res = run_all(rows, a.folds, epochs=a.epochs)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(a.out).write_text(to_markdown(res, a.note), encoding="utf-8")
    for k, v in res["summary"].items():
        print(f"{k:8s} NDCG@10={v['NDCG@10']:.3f} MRR={v['MRR']:.3f} R@50={v['R@50']:.3f}")
    print("written:", a.out)
