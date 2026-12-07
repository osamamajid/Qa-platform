"""Graded IR metrics. `rels` = relevance grades of the ranked list, top first."""
import numpy as np


def _dcg(rels, k):
    return sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(rels[:k]))


def ndcg_at(rels, ideal_rels, k):
    ideal = _dcg(sorted(ideal_rels, reverse=True), k)
    return _dcg(list(rels), k) / ideal if ideal > 0 else 0.0


def precision_at(binary, k):
    return sum(1 for r in binary[:k] if r) / k


def recall_at(binary, total_relevant, k):
    return sum(1 for r in binary[:k] if r) / total_relevant if total_relevant else 0.0


def hit_rate_at(binary, k):
    return 1.0 if any(binary[:k]) else 0.0


def mrr(binary_lists):
    out = []
    for b in binary_lists:
        first = next((i for i, r in enumerate(b) if r), None)
        out.append(0.0 if first is None else 1.0 / (first + 1))
    return float(np.mean(out)) if out else 0.0


def map_at(binary, total_relevant, k):
    hits, s = 0, 0.0
    for i, r in enumerate(binary[:k]):
        if r:
            hits += 1
            s += hits / (i + 1)
    denom = min(total_relevant, k)
    return s / denom if denom else 0.0
