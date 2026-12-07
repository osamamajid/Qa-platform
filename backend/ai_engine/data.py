"""Dataset import, validation, splitting and training-pair generation.

Accepted inputs: CSV, JSON (list), JSONL, or the grouped demo format
[{"category","tags","answer","questions":[...]}]. Canonical row fields:
question_id, question_title, question_body, answer_text, category, language, tags, duplicate_group.
"""
import csv
import hashlib
import io
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ai_engine.preprocessing import detect_language, normalize


class DatasetError(ValueError):
    pass


@dataclass
class Row:
    question_id: str
    question_title: str
    question_body: str = ""
    answer_text: str = ""
    category: str = ""
    language: str = ""
    tags: list[str] = field(default_factory=list)
    duplicate_group: str = ""


def _row(d: dict, line: int, ns: str = "") -> Row:
    title = (d.get("question_title") or "").strip()
    if not title:
        raise DatasetError(f"line {line}: missing question_title")
    tags = d.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.replace("|", ",").split(",") if t.strip()]
    qid = str(d.get("question_id") or f"r{line}")
    return Row(qid, title, (d.get("question_body") or "").strip(), (d.get("answer_text") or "").strip(),
               (d.get("category") or "").strip(), d.get("language") or detect_language(title), tags,
               str(d.get("duplicate_group") or f"{ns}{qid}"))  # namespaced default: no clash across files


def load_dataset(path) -> list[Row]:
    path = Path(path)
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    ns = hashlib.sha256(raw).hexdigest()[:8] + ":"
    if path.suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text, newline=""))
        return [_row(d, reader.line_num, ns) for d in reader]
    if path.suffix == ".jsonl":
        rows = []
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(_row(json.loads(line), i, ns))
                except json.JSONDecodeError as e:
                    raise DatasetError(f"line {i}: invalid JSON ({e.msg})") from None
        return rows
    data = json.loads(text)
    if data and "questions" in data[0]:  # grouped demo format
        rows, n = [], 0
        for g, t in enumerate(data):
            for q in t["questions"]:
                n += 1
                rows.append(_row({"question_id": f"d{n}", "question_title": q, "answer_text": t["answer"],
                                  "category": t["category"], "tags": t["tags"], "duplicate_group": f"g{g}"}, n))
        return rows
    return [_row(d, i + 1, ns) for i, d in enumerate(data)]


def clean(rows: list[Row]) -> tuple[list[Row], dict]:
    """Drop exact duplicates (same normalized title + answer) and empty rows; report counts."""
    seen, out, dropped = set(), [], 0
    for r in rows:
        key = (normalize(r.question_title), normalize(r.answer_text))
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append(r)
    return out, {"input": len(rows), "kept": len(out), "exact_duplicates_dropped": dropped}


def dataset_version(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def make_group_folds(rows: list[Row], n_folds: int = 5, seed: int = 0) -> list[list[int]]:
    """Split by duplicate_group so no group spans two folds (prevents train/test leakage)."""
    groups = sorted({r.duplicate_group for r in rows})
    random.Random(seed).shuffle(groups)
    fold_of = {g: i % n_folds for i, g in enumerate(groups)}
    folds = [[] for _ in range(n_folds)]
    for i, r in enumerate(rows):
        folds[fold_of[r.duplicate_group]].append(i)
    return folds


def positive_pairs(rows: list[Row], ids: list[int] | None = None) -> list[tuple[int, int]]:
    ids = list(range(len(rows))) if ids is None else ids
    by_g: dict[str, list[int]] = {}
    for i in ids:
        by_g.setdefault(rows[i].duplicate_group, []).append(i)
    return [(a, b) for m in by_g.values() for a in m for b in m if a != b]


def hard_negatives(rows: list[Row], bm25, n: int = 3, ids: list[int] | None = None) -> list[tuple[int, int]]:
    """For each anchor: the n highest-BM25 questions from a different duplicate group."""
    ids = list(range(len(rows))) if ids is None else ids
    allowed = np.zeros(len(rows), dtype=bool)
    allowed[ids] = True
    out = []
    for a in ids:
        s = bm25.scores(rows[a].question_title)
        picked = 0
        for j in np.argsort(-s):
            if allowed[j] and rows[j].duplicate_group != rows[a].duplicate_group:
                out.append((a, int(j)))
                picked += 1
                if picked == n:
                    break
    return out
