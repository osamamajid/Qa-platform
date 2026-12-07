import { Link, useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "../services/api";
import type { Page, QuestionSummary } from "../types";
import { Notice, QuestionRow, Spinner } from "../components/ui";

const SORTS = [["recent", "الأحدث"], ["votes", "الأعلى تصويتاً"], ["views", "الأكثر مشاهدة"], ["unanswered", "بلا إجابة"]];

export function QuestionsPage() {
  const [p, setP] = useSearchParams();
  const page = Number(p.get("page") ?? 1);
  const qs = new URLSearchParams(p);
  qs.set("page_size", "20");
  if (!qs.get("sort")) qs.set("sort", "recent");
  const list = useQuery({ queryKey: ["questions", qs.toString()], queryFn: () => api<Page<QuestionSummary>>(`/questions?${qs}`) });
  const set = (k: string, v: string | null) => { const n = new URLSearchParams(p); if (v) n.set(k, v); else n.delete(k); if (k !== "page") n.delete("page"); setP(n); };
  const pages = list.data ? Math.max(1, Math.ceil(list.data.total / 20)) : 1;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <h1 className="text-2xl font-bold">
          {p.get("tag") ? <>أسئلة الوسم <span dir="ltr" className="font-mono">{p.get("tag")}</span></> : "كل الأسئلة"}
          {list.data && <span className="ms-3 text-base font-normal text-ink-faint">{list.data.total}</span>}
        </h1>
        <Link to="/ask" className="rounded bg-amber px-4 py-2 text-sm text-white">اطرح سؤالاً</Link>
      </div>
      <div className="flex flex-wrap gap-1 border-b border-line pb-3" role="tablist">
        {SORTS.map(([k, label]) => (
          <button key={k} role="tab" aria-selected={qs.get("sort") === k} onClick={() => set("sort", k)}
            className={`rounded px-3 py-1.5 text-sm ${qs.get("sort") === k ? "bg-ink text-paper" : "text-ink-soft hover:bg-white"}`}>{label}</button>
        ))}
        {(p.get("tag") || p.get("category_id")) && <button onClick={() => setP({})} className="ms-auto text-sm text-teal hover:underline">إزالة الفلتر</button>}
      </div>
      {list.isLoading ? <Spinner /> : list.error ? <Notice>{(list.error as Error).message}</Notice> :
        list.data!.items.length === 0 ? <p className="py-10 text-center text-ink-soft">لا توجد أسئلة هنا بعد. <Link className="text-teal" to="/ask">اطرح أول سؤال</Link></p> :
          <ul>{list.data!.items.map((q) => <QuestionRow key={q.id} q={q} />)}</ul>}
      {pages > 1 && (
        <nav className="flex items-center justify-center gap-3 pt-4 text-sm" aria-label="الصفحات">
          <button disabled={page <= 1} onClick={() => set("page", String(page - 1))} className="rounded border border-line px-3 py-1.5 disabled:opacity-40">السابق</button>
          <span>صفحة {page} من {pages}</span>
          <button disabled={page >= pages} onClick={() => set("page", String(page + 1))} className="rounded border border-line px-3 py-1.5 disabled:opacity-40">التالي</button>
        </nav>
      )}
    </div>
  );
}
