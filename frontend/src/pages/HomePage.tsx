import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "../services/api";
import type { Category, Page, QuestionSummary, Tag } from "../types";
import { QuestionRow, Spinner, TagChip } from "../components/ui";

const EXAMPLES = ["كيف استطيع اكتشاف الثغرات والاختراقات في الشبكة", "How to secure SSH against brute force?",
  "الشبكة بطيئة جداً في الشركة كيف اعرف السبب", "خطأ RenderFlex overflowed في فلاتر"];

export function HomePage() {
  const nav = useNavigate();
  const [q, setQ] = useState("");
  const recent = useQuery({ queryKey: ["questions", "recent"], queryFn: () => api<Page<QuestionSummary>>("/questions?sort=recent&page_size=8") });
  const popular = useQuery({ queryKey: ["questions", "votes"], queryFn: () => api<Page<QuestionSummary>>("/questions?sort=views&page_size=5") });
  const cats = useQuery({ queryKey: ["categories"], queryFn: () => api<Category[]>("/categories") });
  const tags = useQuery({ queryKey: ["tags"], queryFn: () => api<Tag[]>("/tags?limit=24") });
  const go = (e: FormEvent) => { e.preventDefault(); if (q.trim()) nav(`/search?q=${encodeURIComponent(q.trim())}`); };
  return (
    <div className="space-y-12">
      <section className="grid gap-8 border-b border-line pb-12 md:grid-cols-[1.4fr_1fr] md:items-end">
        <div className="space-y-5">
          <h1 className="text-4xl font-bold leading-[1.35] md:text-5xl">اسأل بطريقتك.<br />نجد لك من سأل قبلك.</h1>
          <p className="max-w-xl text-lg leading-8 text-ink-soft">أسئلة وأجوبة تقنية في الشبكات والأمن والبرمجة. البحث يفهم المعنى، فيربط سؤالك العربي بسؤال كُتب بالإنجليزية والعكس.</p>
          <form onSubmit={go} role="search" className="flex gap-2">
            <input value={q} onChange={(e) => setQ(e.target.value)} dir="auto" aria-label="سؤالك" placeholder="اكتب مشكلتك هنا"
              className="flex-1 rounded border-2 border-ink bg-white px-4 py-3 outline-none focus:border-teal" />
            <button className="rounded bg-ink px-6 text-paper hover:bg-teal-dark">ابحث</button>
          </form>
        </div>
        <div className="rounded border border-line bg-white p-5">
          <p className="mb-3 text-sm text-ink-soft">جرّب أحد هذه الأسئلة:</p>
          <ul className="space-y-2">
            {EXAMPLES.map((e) => (
              <li key={e}><Link to={`/search?q=${encodeURIComponent(e)}`} dir="auto" className="block rounded px-2 py-1.5 text-[15px] hover:bg-teal-wash hover:text-teal-dark">{e}</Link></li>
            ))}
          </ul>
        </div>
      </section>

      <div className="grid gap-10 md:grid-cols-[1fr_260px]">
        <section>
          <div className="mb-2 flex items-baseline justify-between border-b-2 border-ink pb-2">
            <h2 className="text-xl font-semibold">أحدث الأسئلة</h2>
            <Link to="/questions" className="text-sm text-teal hover:underline">كل الأسئلة</Link>
          </div>
          {recent.isLoading ? <Spinner /> : <ul>{recent.data?.items.map((x) => <QuestionRow key={x.id} q={x} />)}</ul>}
        </section>
        <aside className="space-y-8">
          <div>
            <h2 className="mb-3 font-semibold">الأكثر مشاهدة</h2>
            <ol className="space-y-2.5 text-sm">
              {popular.data?.items.map((x) => <li key={x.id}><Link to={`/questions/${x.id}`} dir="auto" className="text-teal-dark hover:text-teal">{x.title}</Link></li>)}
            </ol>
          </div>
          <div>
            <h2 className="mb-3 font-semibold">التصنيفات</h2>
            <ul className="space-y-1 text-sm">
              {cats.data?.map((c) => (
                <li key={c.id} className="flex justify-between"><Link to={`/questions?category_id=${c.id}`} className="hover:text-teal">{c.name}</Link><span className="text-ink-faint">{c.questions_count}</span></li>
              ))}
            </ul>
          </div>
          <div>
            <h2 className="mb-3 font-semibold">الوسوم الرائجة</h2>
            <div className="flex flex-wrap gap-1.5">{tags.data?.map((t) => <TagChip key={t.id} name={t.name} />)}</div>
          </div>
        </aside>
      </div>
    </div>
  );
}
