"""Convert NSURL-2019 Task 8 (Mawdoo3 Semantic Question Similarity in Arabic) to this project's format.

Input : train.csv with columns question1,question2,label (1 = same meaning). The official test.csv has
        no labels, so only train.csv can be used for evaluation.
Output: data/raw/nsurl2019_q2q.jsonl  — one row per unique question; duplicate_group = connected component
        of label-1 pairs (union-find over positive pairs)
        data/raw/nsurl2019_pairs.jsonl — the original labeled pairs (for pair-classification evaluation)

    python scripts/import_nsurl.py path/to/train.csv

Note: grouping by connected components assumes "same meaning" is transitive; long chains can merge
questions that a human would not call duplicates. Pair-level metrics avoid that assumption.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.preprocessing import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def convert(train_csv: str, out_dir: Path = ROOT / "data/raw") -> dict:
    pairs = list(csv.DictReader(open(train_csv, encoding="utf-8-sig")))
    key_of, text_of = {}, []

    def qid(t: str) -> int:
        k = normalize(t)
        if k not in key_of:
            key_of[k] = len(text_of)
            text_of.append(t.strip())
        return key_of[k]

    parent: list[int] = []

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    labeled = []
    for p in pairs:
        a, b = qid(p["question1"]), qid(p["question2"])
        while len(parent) < len(text_of):
            parent.append(len(parent))
        labeled.append((a, b, int(p["label"])))
        if int(p["label"]) == 1:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "nsurl2019_q2q.jsonl", "w", encoding="utf-8") as f:
        for i, t in enumerate(text_of):
            f.write(json.dumps({"question_id": f"n{i}", "question_title": t, "language": "ar",
                                "duplicate_group": f"nsurl-{find(i)}"}, ensure_ascii=False) + "\n")
    with open(out_dir / "nsurl2019_pairs.jsonl", "w", encoding="utf-8") as f:
        for a, b, y in labeled:
            f.write(json.dumps({"q1": f"n{a}", "q2": f"n{b}", "label": y}) + "\n")
    sizes = {}
    for i in range(len(text_of)):
        sizes[find(i)] = sizes.get(find(i), 0) + 1
    return {"pairs": len(labeled), "positive_pairs": sum(y for *_, y in labeled), "questions": len(text_of),
            "groups": len(sizes), "groups_with_duplicates": sum(1 for s in sizes.values() if s > 1),
            "largest_group": max(sizes.values())}


if __name__ == "__main__":
    print(json.dumps(convert(sys.argv[1]), indent=2))
