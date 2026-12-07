import { useEffect, useState, type FormEvent } from "react";
import { Link, Navigate, useNavigate, useSearchParams } from "react-router-dom";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api, ApiError } from "../services/api";
import type { Category, Question, SearchResponse } from "../types";
import { useAuth } from "../contexts/AuthContext";
import { RichText } from "../components/RichText";
import { Button, Field, Notice, TextArea } from "../components/ui";
import { Highlight } from "../components/Highlight";
import { useToast } from "../components/Toast";
import { matchSpans, queryTerms } from "../hooks/text";

/** Share of the title's meaningful words found in an existing question: an explainable "possible duplicate" signal. */
function overlap(title: string, other: string): number {
  const terms = queryTerms(title);
  if (!terms.size) return 0;
  const hit = new Set(matchSpans(other, terms).filter((s) => s.hit).map((s) => queryTerms(s.text).values().next().value));
  return hit.size / terms.size;
}

function useDebounced<T>(v: T, ms: number) {
  const [d, setD] = useState(v);
  useEffect(() => { const t = setTimeout(() => setD(v), ms); return () => clearTimeout(t); }, [v, ms]);
  return d;
}

export function AskPage() {
  const { user, loading } = useAuth();
  const [p] = useSearchParams();
  const nav = useNavigate();
  const toast = useToast();
  const [title, setTitle] = useState(p.get("title") ?? "");
  const [body, setBody] = useState("");
  const [tags, setTags] = useState("");
  const [category, setCategory] = useState("");
  const [preview, setPreview] = useState(false);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const cats = useQuery({ queryKey: ["categories"], queryFn: () => api<Category[]>("/categories") });
  const dTitle = useDebounced(title.trim(), 600);
  const dupes = useQuery({
    queryKey: ["dupes", dTitle], enabled: dTitle.length >= 10, retry: false,
    queryFn: () => api<SearchResponse>("/search", { body: { query: dTitle, top_k: 5, purpose: "duplicate_check" } }),
  });
  const create = useMutation({
    mutationFn: () => api<Question>("/questions", { body: {
      title, body, category_id: category ? Number(category) : null,
      tags: tags.split(/[,\s]+/).map((t) => t.trim()).filter(Boolean).slice(0, 5) } }),
    onSuccess: (q) => { toast("نُشر سؤالك"); nav(`/questions/${q.id}`); },
    onError: (e: ApiError) => setErrors({ ...e.fields, _: e.fields.title || e.fields.body ? "" : e.message }),
  });
  if (!loading && !user) return <Navigate to="/login?next=/ask" replace />;
  const submit = (e: FormEvent) => { e.preventDefault(); setErrors({}); create.mutate(); };
  return (
    <div className="grid gap-10 lg:grid-cols-[1fr_320px]">
      <form onSubmit={submit} className="space-y-6">
        <h1 className="text-2xl font-bold">اطرح سؤالاً</h1>
        <Field label="العنوان" value={title} onChange={(e) => setTitle(e.target.value)} maxLength={300} dir="auto"
          placeholder="صف المشكلة في جملة واحدة" error={errors.title && "العنوان يجب أن يكون 10 أحرف على الأقل."}
          hint="سنعرض لك الأسئلة المشابهة أثناء الكتابة." />
        <div>
          <div className="mb-1.5 flex gap-4 text-sm">
            <button type="button" onClick={() => setPreview(false)} className={!preview ? "font-medium text-ink" : "text-ink-faint"}>كتابة</button>
            <button type="button" onClick={() => setPreview(true)} className={preview ? "font-medium text-ink" : "text-ink-faint"}>معاينة</button>
          </div>
          {preview ? <div className="min-h-[220px] rounded border border-line bg-white p-4">{body ? <RichText text={body} /> : <span className="text-ink-faint">لا شيء للمعاينة.</span>}</div>
            : <TextArea label="التفاصيل — ضع الأوامر والكود بين ثلاث علامات ` في سطر مستقل" rows={9} value={body} onChange={(e) => setBody(e.target.value)} placeholder="ماذا جربت؟ ما رسالة الخطأ التي ظهرت؟" />}
        </div>
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="الوسوم (حتى 5)" value={tags} onChange={(e) => setTags(e.target.value)} dir="ltr" placeholder="firewall, ubuntu" />
          <label className="block">
            <span className="mb-1.5 block text-sm font-medium">التصنيف</span>
            <select value={category} onChange={(e) => setCategory(e.target.value)} className="w-full rounded border border-line bg-white px-3 py-2.5">
              <option value="">بدون تصنيف</option>
              {cats.data?.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
          </label>
        </div>
        {errors._ && <Notice>{errors._}</Notice>}
        <Button disabled={create.isPending || title.trim().length < 10}>انشر السؤال</Button>
      </form>
      <aside className="lg:pt-14">
        <div className="sticky top-6 rounded border border-line bg-white p-5">
          <h2 className="mb-1 font-semibold">ربما سُئل من قبل</h2>
          <p className="mb-4 text-xs text-ink-faint">نفحص العنوان بخط البحث الذكي قبل النشر.</p>
          {dTitle.length < 10 ? <p className="text-sm text-ink-soft">اكتب العنوان لتظهر الأسئلة المشابهة.</p>
            : dupes.isFetching ? <p className="text-sm text-ink-faint">جارٍ الفحص…</p>
              : (
                <ul className="space-y-3">
                  {dupes.data?.low_confidence && <li className="text-sm text-ink-soft">لا يوجد سؤال قريب واضح. يبدو سؤالك جديداً.</li>}
                  {!dupes.data?.low_confidence && dupes.data?.results.map((r, i) => {
                    const o = overlap(dTitle, r.title);
                    const strong = i === 0 && o >= 0.6;
                    return (
                      <li key={r.question_id} className={`rise rounded p-2 ${strong ? "bg-amber-wash ring-1 ring-amber/40" : ""}`} style={{ ["--i" as string]: i }}>
                        {strong && <div className="mb-1 text-xs font-medium text-amber">قد يكون هذا سؤالك نفسه</div>}
                        <Link to={r.url} target="_blank" dir="auto" className="text-sm text-teal-dark hover:text-teal"><Highlight text={r.title} query={dTitle} /></Link>
                        <div className="mt-1.5 flex items-center gap-2">
                          <div className="meter flex-1" title="نسبة كلمات عنوانك الموجودة في هذا السؤال"><i style={{ width: `${Math.round(o * 100)}%` }} className={strong ? "bg-amber" : "bg-teal"} /></div>
                          <span className="text-[11px] text-ink-faint">{r.accepted_answer ? "له إجابة مقبولة" : `${r.answers_count} إجابة`}</span>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
        </div>
      </aside>
    </div>
  );
}
