import { useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiError } from "../services/api";
import type { Answer, Question, SearchResponse } from "../types";
import { useAuth } from "../contexts/AuthContext";
import { RichText } from "../components/RichText";
import { Button, Notice, Spinner, TagChip, TextArea, VoteControl } from "../components/ui";
import { timeAgo } from "../hooks/format";
import { useToast } from "../components/Toast";

function Byline({ who, when, verb }: { who?: { id: number; username: string; reputation: number } | null; when: string; verb: string }) {
  return (
    <div className="text-xs text-ink-faint">
      {verb} {timeAgo(when)} بواسطة{" "}
      {who ? <Link to={`/users/${who.id}`} className="text-teal-dark hover:underline">{who.username}</Link> : "مستخدم محذوف"}
      {who && <> <span className="text-amber">{who.reputation}</span></>}
    </div>
  );
}

function AcceptedMark() {
  return (
    <div className="flex items-center gap-1.5 text-sm font-medium text-accepted">
      <svg viewBox="0 0 20 20" className="draw h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M4 10.5l4 4 8-9" /></svg>
      الإجابة المقبولة
    </div>
  );
}

function AnswerBlock({ a, q, onChanged }: { a: Answer; q: Question; onChanged: () => void }) {
  const { user } = useAuth();
  const toast = useToast();
  const [err, setErr] = useState("");
  const vote = useMutation({ mutationFn: (v: 1 | -1) => api("/votes", { body: { answer_id: a.id, vote_type: v } }), onSuccess: onChanged, onError: (e: ApiError) => setErr(e.message) });
  const accept = useMutation({ mutationFn: () => api(`/answers/${a.id}/accept`, { method: "POST" }), onSuccess: () => { onChanged(); toast("قُبلت الإجابة"); } });
  const del = useMutation({ mutationFn: () => api(`/answers/${a.id}`, { method: "DELETE" }), onSuccess: onChanged });
  const canEdit = user && (user.id === a.author?.id || user.role !== "user");
  return (
    <article className={`flex gap-5 rounded-e border-s-4 bg-white p-5 transition-colors duration-500 ${a.is_accepted ? "border-accepted" : "border-line"}`} aria-label={a.is_accepted ? "الإجابة المقبولة" : "إجابة"}>
      <VoteControl count={a.votes_count} mine={a.my_vote} disabled={!user} onVote={(v) => vote.mutate(v)} />
      <div className="min-w-0 flex-1 space-y-3">
        {a.is_accepted && <AcceptedMark />}
        <RichText text={a.answer_text} />
        {err && <Notice>{err}</Notice>}
        <div className="flex flex-wrap items-center gap-4 pt-1">
          {user?.id === q.author?.id && !a.is_accepted && (
            <button onClick={() => accept.mutate()} className="text-sm text-accepted hover:underline">اقبل هذه الإجابة</button>
          )}
          {canEdit && <button onClick={() => confirm("حذف هذه الإجابة؟") && del.mutate()} className="text-sm text-ink-faint hover:text-danger">حذف</button>}
          <span className="ms-auto"><Byline who={a.author} when={a.created_at} verb="أُجيب" /></span>
        </div>
      </div>
    </article>
  );
}

export function QuestionPage() {
  const { id } = useParams();
  const { user } = useAuth();
  const nav = useNavigate();
  const qc = useQueryClient();
  const toast = useToast();
  const [answer, setAnswer] = useState("");
  const [comment, setComment] = useState("");
  const [err, setErr] = useState("");
  const q = useQuery({ queryKey: ["question", id], queryFn: () => api<Question>(`/questions/${id}`) });
  const related = useQuery({
    queryKey: ["related", id], enabled: !!q.data,
    queryFn: () => api<SearchResponse>("/search", { body: { query: q.data!.title, top_k: 6, purpose: "related" } }),
  });
  const refresh = () => qc.invalidateQueries({ queryKey: ["question", id] });
  const vote = useMutation({ mutationFn: (v: 1 | -1) => api("/votes", { body: { question_id: Number(id), vote_type: v } }), onSuccess: refresh, onError: (e: ApiError) => setErr(e.message) });
  const post = useMutation({
    mutationFn: () => api("/answers", { body: { question_id: Number(id), answer_text: answer } }),
    onSuccess: () => { setAnswer(""); refresh(); toast("نُشرت إجابتك"); }, onError: (e: ApiError) => setErr(e.fields.answer_text ? "الإجابة قصيرة جداً." : e.message),
  });
  const addComment = useMutation({
    mutationFn: () => api("/comments", { body: { question_id: Number(id), content: comment } }),
    onSuccess: () => { setComment(""); refresh(); toast("أُضيف تعليقك"); }, onError: (e: ApiError) => setErr(e.message),
  });
  const del = useMutation({ mutationFn: () => api(`/questions/${id}`, { method: "DELETE" }), onSuccess: () => nav("/questions") });

  if (q.isLoading) return <Spinner />;
  if (q.error) return <Notice>{(q.error as ApiError).status === 404 ? "هذا السؤال غير موجود أو حُذف." : (q.error as Error).message}</Notice>;
  const d = q.data!;
  const canEdit = user && (user.id === d.author?.id || user.role !== "user");
  const submitAnswer = (e: FormEvent) => { e.preventDefault(); setErr(""); post.mutate(); };
  return (
    <div className="grid gap-10 lg:grid-cols-[1fr_280px]">
      <div className="min-w-0 space-y-8">
        <header className="space-y-3 border-b border-line pb-5">
          <h1 dir="auto" className="text-2xl font-bold leading-[1.6]">{d.title}</h1>
          <div className="flex flex-wrap gap-4 text-xs text-ink-faint">
            <span>{d.views_count} مشاهدة</span><span>{d.answers.length} إجابة</span>{d.category && <span>{d.category.name}</span>}
            {d.status === "closed" && <span className="text-danger">مغلق</span>}
          </div>
        </header>
        <article className="flex gap-5">
          <VoteControl count={d.votes_count} mine={d.my_vote} disabled={!user || user.id === d.author?.id} onVote={(v) => vote.mutate(v)} />
          <div className="min-w-0 flex-1 space-y-4">
            {d.body ? <RichText text={d.body} className="text-[17px]" /> : <p className="text-ink-faint">لا توجد تفاصيل إضافية.</p>}
            <div className="flex flex-wrap gap-1.5">{d.tags.map((t) => <TagChip key={t.id} name={t.name} />)}</div>
            <div className="flex items-center gap-4">
              {canEdit && <button onClick={() => confirm("حذف السؤال وكل إجاباته؟") && del.mutate()} className="text-sm text-ink-faint hover:text-danger">حذف</button>}
              <span className="ms-auto"><Byline who={d.author} when={d.created_at} verb="سُئل" /></span>
            </div>
            <ul className="space-y-1.5 border-t border-line pt-3 text-sm">
              {d.comments.map((c) => <li key={c.id} dir="auto" className="text-ink-soft">{c.content} — <span className="text-xs text-teal-dark">{c.author?.username}</span> <span className="text-xs text-ink-faint">{timeAgo(c.created_at)}</span></li>)}
            </ul>
            {user && (
              <form onSubmit={(e) => { e.preventDefault(); addComment.mutate(); }} className="flex gap-2">
                <input value={comment} onChange={(e) => setComment(e.target.value)} dir="auto" placeholder="أضف تعليقاً قصيراً" aria-label="تعليق"
                  className="flex-1 rounded border border-line bg-white px-3 py-1.5 text-sm outline-none focus:border-teal" />
                <Button variant="quiet" disabled={comment.trim().length < 2}>علّق</Button>
              </form>
            )}
          </div>
        </article>
        {err && <Notice>{err}</Notice>}
        <section className="space-y-4">
          <h2 className="text-lg font-semibold">{d.answers.length ? `${d.answers.length} إجابة` : "لا توجد إجابات بعد"}</h2>
          {d.answers.map((a) => <AnswerBlock key={a.id} a={a} q={d} onChanged={refresh} />)}
        </section>
        <section className="space-y-3 border-t border-line pt-6">
          <h2 className="text-lg font-semibold">إجابتك</h2>
          {user ? (
            <form onSubmit={submitAnswer} className="space-y-3">
              <TextArea label="اكتب الإجابة — ضع الأوامر والكود بين ثلاث علامات ` في سطر مستقل" rows={7} value={answer} onChange={(e) => setAnswer(e.target.value)} />
              <Button disabled={answer.trim().length < 5 || post.isPending}>انشر الإجابة</Button>
            </form>
          ) : <p className="text-sm text-ink-soft"><Link to={`/login?next=/questions/${id}`} className="text-teal">سجّل الدخول</Link> لتكتب إجابة.</p>}
        </section>
      </div>
      <aside>
        <h2 className="mb-3 font-semibold">أسئلة مشابهة</h2>
        {related.isLoading ? <Spinner /> : (
          <ul className="space-y-3 text-sm">
            {related.data?.results.filter((r) => r.question_id !== d.id).slice(0, 5).map((r) => (
              <li key={r.question_id} className="flex gap-2">
                <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${r.accepted_answer ? "bg-accepted" : "bg-line"}`} aria-hidden />
                <Link to={r.url} dir="auto" className="text-teal-dark hover:text-teal">{r.title}</Link>
              </li>
            ))}
          </ul>
        )}
      </aside>
    </div>
  );
}
