/** Shows how a result travelled through the pipeline: which retrieval sources found it,
 *  its Siamese cosine similarity and its LambdaMART score. Scores are relative, not probabilities. */
const SOURCES = [
  { key: "bm25", label: "BM25" },
  { key: "tfidf", label: "TF-IDF" },
  { key: "dense", label: "Siamese (مرشّح دلالي)" },
];

export function RelevanceTrace({ retrieval, semantic, ranking }: {
  retrieval: Record<string, number>; semantic: number; ranking: number;
}) {
  const sim = Math.max(0, Math.min(1, semantic));
  return (
    <div className="flex flex-col items-center gap-2 text-[11px] text-ink-faint" title="مسار النتيجة في خط البحث">
      <div className="flex gap-[3px]">
        {SOURCES.map((s, j) => {
          const hit = s.key in retrieval;
          return (
            <span key={s.key} aria-label={`${s.label}: ${hit ? "وجدها" : "لم يجدها"}`} data-hit={hit}
              style={{ ["--j" as string]: j }} className={`grow-y h-5 w-1.5 rounded-sm ${hit ? "bg-teal" : "bg-line"}`} />
          );
        })}
      </div>
      <div className="w-12" aria-label={`تشابه دلالي ${semantic.toFixed(2)}`}>
        <div className="h-1 rounded-full bg-line">
          <div className="grow-x h-1 rounded-full bg-ink" style={{ width: `${sim * 100}%` }} />
        </div>
        <div className="mt-1 text-center font-mono" dir="ltr">{semantic.toFixed(2)}</div>
      </div>
      <div className="font-mono text-ink-soft" dir="ltr" aria-label="درجة الترتيب LambdaMART">{ranking.toFixed(2)}</div>
    </div>
  );
}
