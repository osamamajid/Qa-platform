"""تدريب وتقييم خط البحث.

التقييم: 4 طيات (folds). في كل طية نأخذ صياغة واحدة من كل مشكلة كسؤال اختبار
لم يرها Siamese ولا LambdaMART أثناء التدريب، ثم نقيس جودة كل مرحلة.
بعدها ندرّب النموذج النهائي على كل البيانات ونحفظه في models/.
"""
import numpy as np

from qa_search.engine import QAEngine, load_questions, relevance

DATA, MODELS = "data/topics.json", "models"


def evaluate(engine, corpus, test_ids, stage):
    m = {"NDCG@10": [], "MRR": [], "P@3 (نفس المشكلة)": [], "Recall@50 (المرحلة 1)": []}
    for qi in test_ids:
        q = corpus[qi]
        n_dup = sum(1 for c in corpus if c.topic == q.topic and c.id != qi)
        # كل المرشحين الخمسين لحساب Recall@50، وأفضل 10 لبقية المقاييس
        allres = engine.search(q.question, top_n=50, exclude=qi, stage=stage)
        rels = [relevance(q, corpus[r["id"]]) for r in allres]
        ideal = sorted([relevance(q, c) for c in corpus if c.id != qi], reverse=True)
        gains = [(2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(rels[:10])]
        m["NDCG@10"].append(sum(gains) / sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal[:10])))
        first = next((i for i, r in enumerate(rels) if r == 2), None)
        m["MRR"].append(0 if first is None else 1 / (first + 1))
        m["P@3 (نفس المشكلة)"].append(sum(r == 2 for r in rels[:3]) / 3)
        m["Recall@50 (المرحلة 1)"].append(sum(r == 2 for r in rels) / n_dup)
    return {k: float(np.mean(v)) for k, v in m.items()}


def main():
    corpus = load_questions(DATA)
    n_topics = max(q.topic for q in corpus) + 1
    print(f"البيانات: {len(corpus)} سؤال، {n_topics} مشكلة مختلفة\n")

    stages = {"hybrid": "BM25+TF-IDF فقط", "siamese": "+ Siamese", "full": "+ LambdaMART (النهائي)"}
    results = {s: [] for s in stages}
    for fold in range(4):
        pos = {}
        test_ids = []
        for q in corpus:
            k = pos.get(q.topic, 0)
            pos[q.topic] = k + 1
            if k == fold:
                test_ids.append(q.id)
        train_ids = [q.id for q in corpus if q.id not in set(test_ids)]
        eng = QAEngine(corpus)
        eng.fit_siamese(train_ids)
        eng.fit_ranker(train_ids)
        for s in stages:
            results[s].append(evaluate(eng, corpus, test_ids, s))

    print("نتائج التقييم (متوسط 4 طيات، أسئلة اختبار لم يرها التدريب):")
    keys = list(results["full"][0])
    print(f"{'المرحلة':<26}" + "".join(f"{k:>24}" for k in keys))
    for s, name in stages.items():
        avg = {k: np.mean([r[k] for r in results[s]]) for k in keys}
        print(f"{name:<26}" + "".join(f"{avg[k]:>24.3f}" for k in keys))

    print("\nتدريب النموذج النهائي على كل البيانات...")
    eng = QAEngine(corpus)
    eng.fit_siamese([q.id for q in corpus], verbose=True)
    eng.fit_ranker([q.id for q in corpus])
    eng.save(MODELS)
    imp = sorted(zip(eng.ranker.feature_importances_, __import__("qa_search.engine", fromlist=["FEATURES"]).FEATURES), reverse=True)
    print("أهم الميزات عند LambdaMART:", ", ".join(f"{n}={v}" for v, n in imp[:6]))
    print(f"تم الحفظ في {MODELS}/")


if __name__ == "__main__":
    main()
