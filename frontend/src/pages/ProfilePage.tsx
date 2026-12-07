import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../services/api";
import type { QuestionSummary } from "../types";
import { useAuth } from "../contexts/AuthContext";
import { Button, Notice, QuestionRow, Spinner } from "../components/ui";
import { timeAgo } from "../hooks/format";

interface Profile {
  user: { id: number; username: string; reputation: number; biography?: string | null; created_at: string; role: string };
  stats: { questions: number; answers: number; accepted: number; votes_cast: number };
  questions: QuestionSummary[];
  answers: { id: number; question_id: number; question_title: string; is_accepted: boolean; votes_count: number; created_at: string }[];
}

export function ProfilePage() {
  const { id } = useParams();
  const { user, refresh } = useAuth();
  const qc = useQueryClient();
  const p = useQuery({ queryKey: ["profile", id], queryFn: () => api<Profile>(`/users/${id}`) });
  const [bio, setBio] = useState<string | null>(null);
  const save = useMutation({
    mutationFn: () => api("/users/me", { method: "PUT", body: { biography: bio } }),
    onSuccess: () => { setBio(null); qc.invalidateQueries({ queryKey: ["profile", id] }); refresh(); },
  });
  if (p.isLoading) return <Spinner />;
  if (p.error) return <Notice>هذا المستخدم غير موجود.</Notice>;
  const d = p.data!;
  const mine = user?.id === d.user.id;
  return (
    <div className="space-y-10">
      <header className="flex flex-wrap items-end gap-8 border-b border-line pb-6">
        <div className="space-y-2">
          <h1 className="text-3xl font-bold" dir="ltr">{d.user.username}</h1>
          <p className="text-sm text-ink-faint">عضو منذ {timeAgo(d.user.created_at)}{d.user.role !== "user" && ` — ${d.user.role === "admin" ? "مدير" : "مشرف"}`}</p>
          {bio === null ? (
            <p className="max-w-xl text-ink-soft" dir="auto">{d.user.biography || (mine ? "لم تكتب نبذة بعد." : "")}{mine && <button onClick={() => setBio(d.user.biography ?? "")} className="ms-2 text-sm text-teal">تعديل</button>}</p>
          ) : (
            <div className="flex max-w-xl gap-2">
              <input value={bio} onChange={(e) => setBio(e.target.value)} dir="auto" maxLength={2000} aria-label="النبذة" className="flex-1 rounded border border-line px-3 py-2" />
              <Button onClick={() => save.mutate()}>احفظ</Button>
            </div>
          )}
        </div>
        <dl className="ms-auto grid grid-cols-5 gap-6 text-center">
          {[["السمعة", d.user.reputation], ["أسئلة", d.stats.questions], ["إجابات", d.stats.answers], ["مقبولة", d.stats.accepted], ["تصويتات", d.stats.votes_cast]].map(([k, v]) => (
            <div key={k}><dt className="text-xs text-ink-faint">{k}</dt><dd className={`text-2xl font-bold tabular-nums ${k === "السمعة" ? "text-amber" : ""}`}>{v}</dd></div>
          ))}
        </dl>
      </header>
      <div className="grid gap-10 md:grid-cols-2">
        <section>
          <h2 className="mb-2 font-semibold">الأسئلة</h2>
          {d.questions.length ? <ul>{d.questions.map((q) => <QuestionRow key={q.id} q={q} />)}</ul> : <p className="text-sm text-ink-faint">لا أسئلة بعد.</p>}
        </section>
        <section>
          <h2 className="mb-2 font-semibold">الإجابات</h2>
          <ul className="divide-y divide-line">
            {d.answers.map((a) => (
              <li key={a.id} className="flex items-center gap-3 py-3 text-sm">
                <span className={`w-10 shrink-0 rounded-sm text-center ${a.is_accepted ? "bg-accepted text-white" : "border border-line"}`}>{a.votes_count}</span>
                <Link to={`/questions/${a.question_id}`} dir="auto" className="text-teal-dark hover:text-teal">{a.question_title}</Link>
              </li>
            ))}
            {!d.answers.length && <li className="py-3 text-sm text-ink-faint">لا إجابات بعد.</li>}
          </ul>
        </section>
      </div>
    </div>
  );
}

export function NotificationsPage() {
  const qc = useQueryClient();
  const n = useQuery({ queryKey: ["notifications"], queryFn: () => api<{ items: { id: number; content: string; is_read: boolean; created_at: string }[] }>("/notifications") });
  const read = useMutation({ mutationFn: (id: number) => api(`/notifications/${id}/read`, { method: "POST" }), onSuccess: () => qc.invalidateQueries({ queryKey: ["notifications"] }) });
  return (
    <div className="mx-auto max-w-2xl space-y-4">
      <h1 className="text-2xl font-bold">الإشعارات</h1>
      {n.isLoading ? <Spinner /> : !n.data?.items.length ? <p className="text-ink-soft">لا إشعارات. ستصلك هنا الإجابات والتعليقات على أسئلتك.</p> : (
        <ul className="divide-y divide-line rounded border border-line bg-white">
          {n.data.items.map((x) => (
            <li key={x.id} className={`flex items-center gap-3 px-4 py-3 ${x.is_read ? "text-ink-soft" : "font-medium"}`}>
              {!x.is_read && <span className="h-2 w-2 rounded-full bg-amber" aria-label="غير مقروء" />}
              <span dir="auto" className="flex-1">{x.content}</span>
              <span className="text-xs text-ink-faint">{timeAgo(x.created_at)}</span>
              {!x.is_read && <button onClick={() => read.mutate(x.id)} className="text-xs text-teal">تم</button>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
