import { useEffect, useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api, ApiError } from "../services/api";
import type { SearchResponse, SearchResult } from "../types";
import { RichText } from "../components/RichText";
import { RelevanceTrace } from "../components/RelevanceTrace";
import { Notice, TagChip } from "../components/ui";
import { Highlight } from "../components/Highlight";
import { CountUp } from "../components/CountUp";
import { LanguageHint } from "../components/LanguageHint";
import { ResultSkeleton } from "../components/Skeleton";
import { LANG_LABEL } from "../hooks/format";

const STAGES = [
  { name: "BM25 + TF-IDF", note: "أفضل 50 مرشحاً بالكلمات" },
  { name: "Siamese", note: "التشابه في المعنى" },
  { name: "LambdaMART", note: "إعادة الترتيب" },
  { name: "النتيجة", note: "أقرب 10 أسئلة" },
];

function PipelineStrip({ running, done }: { running: boolean; done?: SearchResponse }) {
  const [step, setStep] = useState(0);
  useEffect(() => {
    if (!running) return;
    setStep(0);
    const t = setInterval(() => setStep((s) => Math.min(s + 1, STAGES.length - 1)), 260);
    return () => clearInterval(t);
  }, [running]);
  return (
    <ol className={`grid grid-cols-2 gap-px overflow-hidden rounded border border-line bg-line sm:grid-cols-4 ${running ? "flow" : ""}`} aria-label="مراحل البحث" aria-busy={running}>
      {STAGES.map((s, i) => {
        const on = running ? i <= step : !!done;
        return (
          <li key={s.name} className={`px-4 py-3 transition-colors duration-200 ${on ? "bg-ink text-paper" : "bg-white text-ink-faint"}`}>
            <div className={`text-sm ${/[A-Za-z]/.test(s.name) ? "font-mono" : "font-semibold"}`} dir="auto">{s.name}</div>
            <div className={`text-xs ${on ? "text-paper/70" : ""}`}>
              {done && i === 0 ? <><CountUp from={0} to={done.total_candidates} /> مرشحاً</>
                : done && i === 3 ? <><CountUp from={done.total_candidates} to={done.results.length} ms={900} /> نتائج في {Math.round(done.latency_ms)} ms</>
                : s.note}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

function AnswerPanel({ r, q }: { r: SearchResult; q: string }) {
  const a = r.accepted_answer ?? r.top_answer;
  if (!a) {
    return (
      <div className="rounded border border-dashed border-line px-4 py-3 text-sm text-ink-soft">
        لا توجد إجابة بعد. <Link to={r.url} className="text-teal hover:underline">كن أول من يجيب</Link>
      </div>
    );
  }
  return (
    <div className={`rounded-e border-s-4 px-4 py-3 ${a.is_accepted ? "border-accepted bg-accepted-wash" : "border-line bg-white"}`}>
      <div className="mb-1 text-xs font-medium">
        {a.is_accepted ? <span className="text-accepted">✓ الإجابة المقبولة</span> : <span className="text-ink-soft">أعلى إجابة تصويتاً</span>}
        {a.author && <span className="ms-2 font-normal text-ink-faint">{a.author}</span>}
      </div>
      <RichText query={q} text={a.text.length > 600 ? a.text.slice(0, 600) + "…" : a.text} className="text-[15px]" />
    </div>
  );
}

function ResultCard({ r, queryId, q, i }: { r: SearchResult; queryId: number | null; q: string; i: number }) {
  const [sent, setSent] = useState<boolean | null>(null);
  const fb = useMutation({
    mutationFn: (helpful: boolean) => api(`/search/${queryId}/feedback`, { body: { question_id: r.question_id, helpful } }),
    onSuccess: (_d, helpful) => setSent(helpful),
    onError: () => setSent(null),
  });
  return (
    <li className="rise grid grid-cols-[auto_1fr] gap-x-5 border-b border-line py-6 last:border-0" style={{ ["--i" as string]: i }}>
      <div className="flex flex-col items-center gap-3 pt-1">
        <span className="text-2xl font-bold tabular-nums text-ink-faint" aria-label={`الترتيب ${r.rank}`}>{r.rank}</span>
        <RelevanceTrace retrieval={r.retrieval_scores} semantic={r.semantic_score} ranking={r.ranking_score} />
      </div>
      <div className="min-w-0 space-y-3">
        <div>
          <Link to={r.url} dir="auto" className="text-lg font-semibold leading-8 text-ink hover:text-teal"><Highlight text={r.title} query={q} /></Link>
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-xs text-ink-soft">
            {r.category && <span className="me-1">{r.category}</span>}
            {r.tags.map((t) => <TagChip key={t} name={t} />)}
            <span className="ms-auto text-ink-faint">{r.votes_count} تصويت · {r.answers_count} إجابة · {LANG_LABEL[r.language] ?? r.language}</span>
          </div>
        </div>
        <AnswerPanel r={r} q={q} />
        <div className="flex items-center gap-3 text-xs text-ink-soft">
          {queryId === null ? null : sent === null ? (
            <>
              <span>هل هذه النتيجة تجيب عن سؤالك؟</span>
              <button className="rounded border border-line px-2 py-1 transition-colors hover:border-accepted hover:text-accepted" disabled={fb.isPending} onClick={() => fb.mutate(true)}>نعم</button>
              <button className="rounded border border-line px-2 py-1 hover:border-danger hover:text-danger" disabled={fb.isPending} onClick={() => fb.mutate(false)}>لا</button>
            </>
          ) : <span className="toast-in text-accepted">✓ سُجّل تقييمك ويُستخدم لتحسين الترتيب.</span>}
        </div>
      </div>
    </li>
  );
}

export function SearchPage() {
  const [params, setParams] = useSearchParams();
  const q = params.get("q") ?? "";
  const [draft, setDraft] = useState(q);
  const [topK, setTopK] = useState(10);
  useEffect(() => { setDraft(q); setTopK(10); }, [q]);
  const search = useQuery({
    queryKey: ["search", q, topK],
    queryFn: () => api<SearchResponse>("/search", { body: { query: q, top_k: topK } }),
    enabled: q.trim().length >= 2, retry: false, staleTime: 60_000, placeholderData: (prev) => prev,
  });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (draft.trim()) setParams({ q: draft.trim() });
  };
  const err = search.error as ApiError | null;
  return (
    <div className="space-y-8">
      <section className="space-y-4">
        <h1 className="text-3xl font-bold leading-tight">ما المشكلة التي تواجهها؟</h1>
        <p className="max-w-2xl text-ink-soft">اكتبها كما تشرحها لزميلك. نبحث عن الأسئلة القريبة في المعنى، حتى لو استُخدمت كلمات مختلفة أو لغة أخرى.</p>
        <form onSubmit={submit} role="search" className="flex flex-col gap-3 sm:flex-row">
          <input autoFocus value={draft} onChange={(e) => setDraft(e.target.value)} dir="auto" maxLength={1000}
            aria-label="سؤالك" placeholder="مثال: كيف استطيع اكتشاف الثغرات والاختراقات في الشبكة"
            className="flex-1 rounded border-2 border-ink bg-white px-4 py-3.5 text-lg outline-none focus:border-teal focus:ring-4 focus:ring-teal/15" />
          <button className="rounded bg-ink px-8 py-3.5 text-lg font-medium text-paper hover:bg-teal-dark">ابحث</button>
        </form>
        <div className="h-6"><LanguageHint text={draft} /></div>
        {q && <PipelineStrip running={search.isFetching} done={search.isFetching ? undefined : search.data} />}
      </section>

      {search.isFetching && !search.data && <ResultSkeleton />}

      {err && <Notice>{err.status === 422 ? "اكتب سؤالاً من كلمتين على الأقل." : err.message}</Notice>}

      {search.data && !search.isFetching && search.data.results.length === 0 && (
        <div className="rounded border border-line bg-white p-8 text-center">
          <p className="mb-4">لم نجد أسئلة قريبة من سؤالك.</p>
          <Link to={`/ask?title=${encodeURIComponent(q)}`} className="rounded bg-amber px-4 py-2 text-white">اطرح سؤالك على المجتمع</Link>
        </div>
      )}

      {search.data && search.data.results.length > 0 && (
        <section aria-live="polite" className={search.isFetching ? "opacity-60" : ""}>
          <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2 border-b-2 border-ink pb-2">
            <h2 className="font-semibold">الأسئلة الأقرب لسؤالك</h2>
            <span className="text-xs text-ink-faint" dir="ltr">model {search.data.model_version}{search.data.cached ? " · cached" : ""}</span>
          </div>
          {search.data.low_confidence && (
            <div className="my-4"><Notice kind="info">
              لم نجد سؤالاً يشترك مع سؤالك في كلماته. النتائج التالية هي الأقرب في المعنى وقد لا تكون مرتبطة.{" "}
              <Link to={`/ask?title=${encodeURIComponent(q)}`} className="font-medium underline">اطرح سؤالك على المجتمع</Link>
            </Notice></div>
          )}
          <ol key={search.data.query_id ?? q}>{search.data.results.map((r, i) => (
            <ResultCard key={r.question_id} r={r} queryId={search.data!.query_id} q={search.data!.query} i={i} />))}</ol>
          <div className="mt-6 flex flex-wrap items-center justify-between gap-3">
            {topK < 30 && search.data.results.length === topK ? (
              <button onClick={() => setTopK(topK + 10)} className="rounded border border-line bg-white px-4 py-2 text-sm hover:border-ink">عرض 10 نتائج أخرى</button>
            ) : <span />}
            <Link to={`/ask?title=${encodeURIComponent(q)}`} className="text-sm text-teal hover:underline">لم تجد جوابك؟ اطرح سؤالاً جديداً</Link>
          </div>
          <p className="mt-6 text-xs leading-6 text-ink-faint">
            الأعمدة الثلاثة بجانب كل نتيجة تبيّن مصادر الاسترجاع التي وجدتها (BM25، TF-IDF، Siamese). الرقم تحتها هو التشابه الدلالي (جيب التمام بين −1 و1)،
            والرقم الأخير درجة ترتيب LambdaMART. كلاهما درجة نسبية للمقارنة بين النتائج وليس احتمالاً أو ضماناً لصحة الإجابة.
          </p>
        </section>
      )}
    </div>
  );
}
