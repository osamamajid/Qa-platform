"""Experiments A–F, ablation, Arabic vs English breakdown, latency, error analysis.

Protocol: 5-fold cross-validation grouped by duplicate_group. For fold f:
  test queries = fold f; LambdaMART trained on queries of fold f+1; Siamese trained on the other 3 folds.
Every question of the dataset is in the index (as on a live site); the query itself is excluded.
No test-fold question or its duplicates is seen by either model during training.
"""
import resource
import time

import numpy as np

from ai_engine.data import Row, make_group_folds
from ai_engine.evaluation.metrics import hit_rate_at, map_at, mrr, ndcg_at, precision_at, recall_at
from ai_engine.inference import SearchPipeline, grade
from ai_engine.ranking import FEATURES, LambdaMART

EXPERIMENTS = {
    "A": ("BM25 only", "bm25", False),
    "B": ("TF-IDF only", "tfidf", False),
    "C": ("BM25 + TF-IDF (RRF fusion, top-50)", "lexical", False),
    "D": ("Siamese only (full-corpus cosine)", "siamese_only", False),
    "E": ("BM25 + TF-IDF + Siamese (cosine rerank of top-50)", "lexical+siamese", False),
    "F": ("BM25 + TF-IDF + Siamese + LambdaMART", "full", False),
    "F+dense": ("F with Siamese as a 3rd candidate source", "full", True),
}

ABLATION_GROUPS = {
    "lexical scores": ["bm25", "bm25_rank", "tfidf", "tfidf_rank", "rrf", "in_both_lexical",
                       "title_word_cos", "title_char_cos", "answer_sim"],
    "siamese/dense": ["siamese", "siamese_rank", "dense", "dense_rank"],
    "overlap": ["word_jaccard", "char3_jaccard", "keyword_match"],
    "metadata": ["q_len", "len_ratio", "lang_match", "category_match", "tag_overlap", "answer_count",
                 "has_accepted", "votes", "historical_ctr"],
}

METRIC_KEYS = ["P@5", "P@10", "R@10", "R@50", "HR@10", "NDCG@5", "NDCG@10", "MRR", "MAP@10"]


def _query_metrics(p: SearchPipeline, qi: int, stage: str) -> dict:
    q = p.qs[p.pos[qi]]
    res = p.search(q.title, top_k=50, exclude_ids={q.id}, stage=stage).results
    grades = [grade(q, p.qs[p.pos[h.question_id]]) for h in res]
    binary = [g == 3 for g in grades]
    n_dup = sum(1 for c in p.qs if c.id != q.id and c.group == q.group)
    ideal = [grade(q, c) for c in p.qs if c.id != q.id]
    return {"P@5": precision_at(binary, 5), "P@10": precision_at(binary, 10),
            "R@10": recall_at(binary, n_dup, 10), "R@50": recall_at(binary, n_dup, 50),
            "HR@10": hit_rate_at(binary, 10), "NDCG@5": ndcg_at(grades, ideal, 5),
            "NDCG@10": ndcg_at(grades, ideal, 10), "MRR": mrr([binary]), "MAP@10": map_at(binary, n_dup, 10),
            "_top3": [h.question_id for h in res[:3]]}


def run_all(rows: list[Row], n_folds: int = 5, seed: int = 0, epochs: int = 20, log=print,
            max_queries_per_fold: int | None = None, pairs: list[tuple[int, int, int]] | None = None) -> dict:
    """pairs: optional labeled (i, j, label) question pairs for pair-level accuracy/F1 on held-out folds."""
    import random
    folds = make_group_folds(rows, n_folds, seed)
    gsize: dict = {}
    for r in rows:
        gsize[r.duplicate_group] = gsize.get(r.duplicate_group, 0) + 1
    fold_of = {i: k for k, fo in enumerate(folds) for i in fo}
    pair_scores = {"tfidf": [], "siamese": [], "full_rank_score": []}
    per_query = {k: {} for k in EXPERIMENTS}
    ablation = {g: [] for g in ["(all features)"] + list(ABLATION_GROUPS)}
    latencies, importances, embed_ms = [], [], []
    for f in range(n_folds):
        test, rank_ids = folds[f], folds[(f + 1) % n_folds]
        test = [i for i in test if gsize[rows[i].duplicate_group] > 1]   # queries that have a duplicate
        if max_queries_per_fold and len(test) > max_queries_per_fold:
            test = sorted(random.Random(seed + f).sample(test, max_queries_per_fold))
        sia_ids = [i for k, fo in enumerate(folds) if k not in (f, (f + 1) % n_folds) for i in fo]
        pipes = {}
        for dense in (False, True):
            t = time.perf_counter()
            pipes[dense] = SearchPipeline.train(rows, sia_ids, rank_ids, siamese_epochs=epochs, use_dense=dense)
            log(f"fold {f + 1}/{n_folds} dense={dense}: trained in {time.perf_counter() - t:.1f}s")
        embed_ms.append(pipes[True].embed_ms / max(1, len(rows)))
        importances.append(pipes[False].ranker.feature_importance())
        for key, (_, stage, dense) in EXPERIMENTS.items():
            for qi in test:
                per_query[key][qi] = _query_metrics(pipes[dense], qi, stage)
        p = pipes[False]
        if pairs:  # held-out pairs: both questions in the test fold (never seen by Siamese or ranker)
            from ai_engine.preprocessing import semantic_text
            hold = [(a, b, y) for a, b, y in pairs if fold_of[a] == f and fold_of[b] == f]
            feat_cache: dict = {}
            for a, b, y in hold:
                ta, tb = rows[a].question_title, rows[b].question_title
                ea, eb = p.encoder.encode([semantic_text(ta), semantic_text(tb)])
                pair_scores["siamese"].append((f, float(ea @ eb), y))
                pair_scores["tfidf"].append((f, float(p.tfidf.scores(ta)[b]), y))
                if a not in feat_cache:  # normal top-50 candidates; b not retrieved → pipeline says "not similar"
                    X, cands = p.features(ta, {a})
                    feat_cache[a] = ({c.doc_idx: j for j, c in enumerate(cands)}, p.ranker.predict(X) if len(cands) else [])
                pos, sc_all = feat_cache[a]
                sc = float(sc_all[pos[b]]) if b in pos else -99.0
                pair_scores["full_rank_score"].append((f, sc, y))
        for qi in test:
            t = time.perf_counter()
            p.search(p.qs[qi].title, exclude_ids={qi})
            latencies.append((time.perf_counter() - t) * 1000)
        # ablation: retrain LambdaMART without each feature group, same folds
        Xtr, ytr, gtr = p.training_matrix(rank_ids, include_self=1 / 3)  # same as experiment F
        tests = [(qi, *p.features(p.qs[qi].title, {qi})) for qi in test]
        for name, drop in [("(all features)", [])] + list(ABLATION_GROUPS.items()):
            keep = [i for i, n in enumerate(FEATURES) if n not in drop]
            m = LambdaMART().fit(Xtr[:, keep], ytr, gtr, feature_names=[FEATURES[i] for i in keep])
            for qi, X, cands in tests:
                q = p.qs[qi]
                order = np.argsort(-m.predict(X[:, keep]), kind="stable")
                grades = [grade(q, p.qs[cands[o].doc_idx]) for o in order]
                ablation[name].append(ndcg_at(grades, [grade(q, c) for c in p.qs if c.id != q.id], 10))
    summary = {k: {m: float(np.mean([v[m] for v in per_query[k].values()])) for m in METRIC_KEYS}
               for k in EXPERIMENTS}
    pair_eval = _pair_eval(pair_scores) if pairs else None
    by_lang = {}
    for lang in ("ar", "en", "mixed"):
        ids = [i for i in per_query["F"] if rows[i].language == lang]  # evaluated (sampled) queries only
        if ids:
            by_lang[lang] = {"n": len(ids), **{k: {m: float(np.mean([per_query[k][i][m] for i in ids]))
                                                   for m in ("NDCG@10", "MRR", "R@50")} for k in ("C", "F", "F+dense")}}
    imp = {}
    for d in importances:
        for k, v in d.items():
            imp[k] = imp.get(k, 0) + v / len(importances)
    lat = np.array(latencies)
    worst = sorted(per_query["F"], key=lambda i: (per_query["F"][i]["NDCG@10"], i))[:12]
    return {
        "n_questions": len(rows), "n_groups": len({r.duplicate_group for r in rows}), "n_folds": n_folds,
        "n_queries": len(per_query["F"]), "pair_eval": pair_eval,
        "summary": summary, "by_language": by_lang,
        "ablation_ndcg10": {k: float(np.mean(v)) for k, v in ablation.items()},
        "feature_importance_gain": dict(sorted(imp.items(), key=lambda x: -x[1])),
        "performance": {"latency_mean_ms": float(lat.mean()), "latency_p95_ms": float(np.percentile(lat, 95)),
                        "throughput_qps_single_thread": float(1000 / lat.mean()),
                        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                        "embedding_ms_per_question": float(np.mean(embed_ms))},
        "errors": [{"query": rows[i].question_title, "ndcg10": per_query["F"][i]["NDCG@10"],
                    "top3": [rows[j].question_title for j in per_query["F"][i]["_top3"]],
                    "same_group_top3": [rows[j].duplicate_group == rows[i].duplicate_group
                                        for j in per_query["F"][i]["_top3"]]} for i in worst],
    }


def _pair_eval(scores: dict) -> dict:
    """Threshold chosen on the other folds' pairs, applied to this fold's pairs (no tuning on test)."""
    out = {}
    for name, rows in scores.items():
        if not rows:
            continue
        folds = sorted({f for f, *_ in rows})
        tp = fp = fn = tn = 0
        for f in folds:
            train = [(s, y) for g, s, y in rows if g != f] or [(s, y) for g, s, y in rows]
            cands = sorted({s for s, _ in train})
            best = max(cands, key=lambda t: sum((s >= t) == bool(y) for s, y in train))
            for g, s, y in rows:
                if g == f:
                    pred = s >= best
                    tp += pred and y; fp += pred and not y; fn += (not pred) and y; tn += (not pred) and not y
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[name] = {"pairs": tp + fp + fn + tn, "accuracy": (tp + tn) / max(1, tp + fp + fn + tn),
                     "precision": prec, "recall": rec, "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
    return out


def to_markdown(r: dict, dataset_note: str) -> str:
    L = ["# Research results — hybrid retrieval & ranking", "",
         f"_Generated by `scripts/evaluate.py` on {time.strftime('%Y-%m-%d %H:%M')}. Every number below comes from that run._", "",
         f"**Dataset:** {dataset_note} — {r['n_questions']} questions, {r['n_groups']} duplicate groups. "
         f"**Protocol:** {r['n_folds']}-fold CV grouped by duplicate group (Siamese: 3 folds, LambdaMART: 1 fold, "
         "test: 1 unseen fold). Relevant = same duplicate group (grade 3); graded NDCG also uses tag (2) and category (1). "
         f"Queries evaluated: {r.get('n_queries')} (questions that have at least one duplicate).", "",
         "## Experiments A–F", "", "| Exp | Method | " + " | ".join(METRIC_KEYS) + " |",
         "|---|---|" + "---|" * len(METRIC_KEYS)]
    for k, (name, _, _) in EXPERIMENTS.items():
        L.append(f"| {k} | {name} | " + " | ".join(f"{r['summary'][k][m]:.3f}" for m in METRIC_KEYS) + " |")
    if r.get("pair_eval"):
        L += ["", "## Pair classification on held-out labeled pairs (same meaning: yes/no)", "",
              "Threshold picked on the other folds' pairs. Not the official test set (its labels are not public).", "",
              "| Score used | Pairs | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|---|"]
        for k, v in r["pair_eval"].items():
            L.append(f"| {k} | {v['pairs']} | {v['accuracy']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} | {v['F1']:.3f} |")
    L += ["", "## Arabic vs English vs mixed queries", "", "| Language | n | Exp | NDCG@10 | MRR | R@50 |", "|---|---|---|---|---|---|"]
    for lang, d in r["by_language"].items():
        for k in ("C", "F", "F+dense"):
            L.append(f"| {lang} | {d['n']} | {k} | {d[k]['NDCG@10']:.3f} | {d[k]['MRR']:.3f} | {d[k]['R@50']:.3f} |")
    L += ["", "## Ablation (LambdaMART NDCG@10 with a feature group removed)", "", "| Removed | NDCG@10 |", "|---|---|"]
    L += [f"| {k} | {v:.3f} |" for k, v in r["ablation_ndcg10"].items()]
    L += ["", "## Feature importance (mean gain, top 10)", "", "| Feature | Gain |", "|---|---|"]
    L += [f"| {k} | {v:.1f} |" for k, v in list(r["feature_importance_gain"].items())[:10]]
    p = r["performance"]
    L += ["", "## Performance (this machine, CPU, single thread)", "",
          f"- Mean query latency: {p['latency_mean_ms']:.1f} ms; P95: {p['latency_p95_ms']:.1f} ms; throughput ≈ {p['throughput_qps_single_thread']:.0f} q/s",
          f"- Embedding time: {p['embedding_ms_per_question']:.3f} ms per question; peak RSS: {p['max_rss_mb']:.0f} MB",
          "", "## Error analysis (12 worst queries for F)", "", "| Query | NDCG@10 | Top-3 returned (✓ = true duplicate) |", "|---|---|---|"]
    for e in r["errors"]:
        top = " · ".join(("✓ " if ok else "✗ ") + t for t, ok in zip(e["top3"], e["same_group_top3"]))
        L.append(f"| {e['query']} | {e['ndcg10']:.2f} | {top} |")
    return "\n".join(L) + "\n"
