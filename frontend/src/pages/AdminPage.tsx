import { useRef, useState } from "react";
import { Navigate } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, ApiError } from "../services/api";
import { useAuth } from "../contexts/AuthContext";
import { Button, Notice, Spinner } from "../components/ui";

interface Dashboard {
  totals: Record<"users" | "questions" | "answers" | "searches" | "open_reports", number>;
  search_volume: { date: string; count: number; avg_latency_ms: number }[];
  search_success: { searches_with_feedback: number; searches_marked_helpful: number; rate: number | null };
  top_queries: { query: string; count: number }[];
  latency_ms: { mean: number; p95: number };
  active_model: { version: string | null; metrics: Record<string, unknown> | null };
  index: { questions_indexed: number };
}
interface Model { id: number; model_version: string; model_type: string; status: string; created_at: string; evaluation_metrics: Record<string, any> | null }
interface Research { summary: Record<string, Record<string, number>> }

const TABS = ["نظرة عامة", "النماذج", "سجل البحث", "المستخدمون"] as const;

function Stat({ label, value }: { label: string; value: string | number }) {
  return <div className="border-s-2 border-line ps-4"><div className="text-xs text-ink-faint">{label}</div><div className="text-2xl font-bold tabular-nums">{value}</div></div>;
}

function Overview() {
  const d = useQuery({ queryKey: ["admin", "dash"], queryFn: () => api<Dashboard>("/admin/dashboard") });
  const a = useQuery({ queryKey: ["admin", "analytics"], queryFn: () => api<{ queries_by_language: Record<string, number>; helpful_results_by_rank: { rank: number; count: number }[] }>("/admin/analytics") });
  if (d.isLoading) return <Spinner />;
  if (!d.data) return <Notice>{(d.error as Error)?.message}</Notice>;
  const x = d.data;
  const cv = (x.active_model.metrics as any)?.holdout as Record<string, number> | undefined;
  return (
    <div className="space-y-10">
      <div className="grid grid-cols-2 gap-6 md:grid-cols-6">
        <Stat label="المستخدمون" value={x.totals.users} /><Stat label="الأسئلة" value={x.totals.questions} />
        <Stat label="الإجابات" value={x.totals.answers} /><Stat label="عمليات البحث" value={x.totals.searches} />
        <Stat label="زمن البحث (متوسط / P95)" value={`${x.latency_ms.mean} / ${x.latency_ms.p95} ms`} />
        <Stat label="نجاح البحث" value={x.search_success.rate === null ? "لا تقييمات" : `${Math.round(x.search_success.rate * 100)}%`} />
      </div>
      <div className="grid gap-8 lg:grid-cols-2">
        <section>
          <h3 className="mb-3 font-semibold">حجم البحث يومياً</h3>
          <div className="h-56 rounded border border-line bg-white p-3" dir="ltr">
            <ResponsiveContainer><LineChart data={x.search_volume}><CartesianGrid stroke="#E7ECED" vertical={false} /><XAxis dataKey="date" fontSize={11} /><YAxis fontSize={11} allowDecimals={false} /><Tooltip /><Line dataKey="count" stroke="#0E7C86" strokeWidth={2} dot={false} name="searches" /></LineChart></ResponsiveContainer>
          </div>
        </section>
        <section>
          <h3 className="mb-3 font-semibold">ترتيب النتائج التي قُيّمت مفيدة</h3>
          <div className="h-56 rounded border border-line bg-white p-3" dir="ltr">
            <ResponsiveContainer><BarChart data={a.data?.helpful_results_by_rank ?? []}><CartesianGrid stroke="#E7ECED" vertical={false} /><XAxis dataKey="rank" fontSize={11} /><YAxis fontSize={11} allowDecimals={false} /><Tooltip /><Bar dataKey="count" fill="#2F855A" name="helpful" /></BarChart></ResponsiveContainer>
          </div>
        </section>
      </div>
      <div className="grid gap-8 lg:grid-cols-2">
        <section>
          <h3 className="mb-3 font-semibold">النموذج الفعّال</h3>
          <p className="font-mono text-sm" dir="ltr">{x.active_model.version ?? "none"} · {x.index.questions_indexed} indexed</p>
          {cv?.["NDCG@10"] != null && <p className="mt-2 text-sm text-ink-soft">على أسئلة اختبار لم يرها التدريب ({cv.queries}): NDCG@10 = {cv["NDCG@10"].toFixed(3)}، MRR = {cv.MRR?.toFixed(3)}</p>}
        </section>
        <section>
          <h3 className="mb-3 font-semibold">أكثر ما يُبحث عنه</h3>
          <ol className="space-y-1 text-sm">{x.top_queries.map((q) => <li key={q.query} className="flex gap-3"><span className="w-6 text-ink-faint">{q.count}</span><span dir="auto">{q.query}</span></li>)}</ol>
        </section>
      </div>
    </div>
  );
}

function Models() {
  const qc = useQueryClient();
  const [msg, setMsg] = useState<{ kind: "error" | "info"; text: string } | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const models = useQuery({ queryKey: ["admin", "models"], queryFn: () => api<Model[]>("/admin/models"), refetchInterval: 5000 });
  const research = useQuery({ queryKey: ["research"], queryFn: () => api<Research | null>("/admin/research") });
  const act = useMutation({
    mutationFn: ({ id, op }: { id: number; op: "evaluate" | "activate" }) => api(`/admin/models/${id}/${op}`, { method: "POST" }),
    onSuccess: (_d, v) => { setMsg({ kind: "info", text: v.op === "evaluate" ? "بدأ التقييم. ستظهر النتائج هنا خلال ثوانٍ." : "تم تفعيل النموذج." }); qc.invalidateQueries({ queryKey: ["admin"] }); },
    onError: (e: ApiError) => setMsg({ kind: "error", text: e.message }),
  });
  const train = useMutation({ mutationFn: () => api("/admin/models/train", { method: "POST" }), onSuccess: () => setMsg({ kind: "info", text: "بدأ تدريب نموذج مرشّح جديد من بيانات قاعدة البيانات. لن يُفعَّل تلقائياً." }) });
  const upload = useMutation({
    mutationFn: (f: File) => { const fd = new FormData(); fd.append("file", f); return api<{ imported_questions: number }>("/admin/datasets", { form: fd }); },
    onSuccess: (r) => setMsg({ kind: "info", text: `استُورد ${r.imported_questions} سؤالاً وأعيدت الفهرسة.` }),
    onError: (e: ApiError) => setMsg({ kind: "error", text: e.message }),
  });
  const jobs = useQuery({ queryKey: ["admin", "jobs"], queryFn: () => api<{ id: string; kind: string; target: string | null; status: string; error: string | null; started_at: number }[]>("/admin/jobs"), refetchInterval: 3000 });
  const rows = research.data ? Object.entries(research.data.summary) : [];
  return (
    <div className="space-y-8">
      {msg && <Notice kind={msg.kind}>{msg.text}</Notice>}
      <div className="flex flex-wrap gap-3">
        <Button onClick={() => train.mutate()}>درّب نموذجاً مرشّحاً</Button>
        <Button variant="quiet" onClick={() => fileRef.current?.click()}>استورد بيانات (CSV / JSON / JSONL)</Button>
        <input ref={fileRef} type="file" accept=".csv,.json,.jsonl" hidden onChange={(e) => e.target.files?.[0] && upload.mutate(e.target.files[0])} />
      </div>
      {!!jobs.data?.length && (
        <section aria-label="المهام">
          <h3 className="mb-2 font-semibold">آخر المهام</h3>
          <ul className="divide-y divide-line rounded border border-line bg-white text-sm">
            {jobs.data.slice(0, 5).map((j) => (
              <li key={j.id} className="flex flex-wrap items-center gap-3 px-4 py-2">
                <span className={`rounded-sm px-2 py-0.5 text-xs ${j.status === "done" ? "bg-accepted-wash text-accepted" : j.status === "failed" ? "bg-danger/10 text-danger" : "bg-amber-wash text-amber"}`}>
                  {{ running: "قيد التنفيذ", done: "اكتملت", failed: "فشلت" }[j.status] ?? j.status}</span>
                <span>{j.kind === "train" ? "تدريب نموذج" : "تقييم"}</span>
                {j.target && <span className="font-mono text-xs" dir="ltr">{j.target}</span>}
                {j.error && <span className="w-full font-mono text-xs text-danger" dir="ltr">{j.error}</span>}
              </li>
            ))}
          </ul>
        </section>
      )}
      <table className="w-full text-sm">
        <thead className="border-b-2 border-ink text-start"><tr><th className="py-2 text-start">الإصدار</th><th className="text-start">النوع</th><th className="text-start">الحالة</th><th className="text-start">التقييم</th><th /></tr></thead>
        <tbody className="divide-y divide-line">
          {models.data?.map((m) => {
            const ev = m.evaluation_metrics?.holdout;
            return (
              <tr key={m.id}>
                <td className="py-3 font-mono" dir="ltr">{m.model_version}</td>
                <td className="font-mono text-xs" dir="ltr">{m.model_type}</td>
                <td><span className={`rounded-sm px-2 py-0.5 text-xs ${m.status === "active" ? "bg-accepted text-white" : m.status === "candidate" ? "bg-amber-wash text-amber" : "text-ink-faint"}`}>{{ active: "فعّال", candidate: "مرشّح", retired: "متقاعد" }[m.status]}</span></td>
                <td className="font-mono text-xs" dir="ltr">{ev?.["NDCG@10"] != null ? `held-out NDCG@10 ${Number(ev["NDCG@10"]).toFixed(3)} · MRR ${Number(ev.MRR).toFixed(3)}` : "no held-out eval"}</td>
                <td className="space-x-2 space-x-reverse text-end">
                  <Button variant="quiet" onClick={() => act.mutate({ id: m.id, op: "evaluate" })}>قيّم</Button>
                  {m.status !== "active" && ev?.["NDCG@10"] != null && <Button onClick={() => confirm(`تفعيل ${m.model_version} للبحث الحي؟`) && act.mutate({ id: m.id, op: "activate" })}>فعّل</Button>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {rows.length > 0 && (
        <section>
          <h3 className="mb-1 font-semibold">مقارنة التجارب A–F (NDCG@10)</h3>
          <p className="mb-3 text-xs text-ink-faint">من آخر تشغيل لـ scripts/evaluate.py على بيانات العرض التجريبية.</p>
          <div className="h-64 rounded border border-line bg-white p-3" dir="ltr">
            <ResponsiveContainer><BarChart data={rows.map(([k, v]) => ({ exp: k, ndcg: +v["NDCG@10"].toFixed(3), mrr: +v.MRR.toFixed(3) }))}>
              <CartesianGrid stroke="#E7ECED" vertical={false} /><XAxis dataKey="exp" fontSize={11} /><YAxis fontSize={11} domain={[0, 1]} /><Tooltip />
              <Bar dataKey="ndcg" fill="#0E7C86" name="NDCG@10" /><Bar dataKey="mrr" fill="#C9821B" name="MRR" /></BarChart></ResponsiveContainer>
          </div>
        </section>
      )}
    </div>
  );
}

function Logs() {
  const l = useQuery({ queryKey: ["admin", "logs"], queryFn: () => api<{ items: { id: number; query: string; language: string; candidates: number; latency_ms: number; created_at: string }[] }>("/admin/search-logs") });
  return (
    <table className="w-full text-sm">
      <thead className="border-b-2 border-ink"><tr><th className="py-2 text-start">الاستعلام</th><th className="text-start">اللغة</th><th className="text-start">المرشحون</th><th className="text-start">الزمن</th></tr></thead>
      <tbody className="divide-y divide-line">{l.data?.items.map((r) => (
        <tr key={r.id}><td className="py-2" dir="auto">{r.query}</td><td>{r.language}</td><td className="tabular-nums">{r.candidates}</td><td className="tabular-nums" dir="ltr">{r.latency_ms?.toFixed(0)} ms</td></tr>
      ))}</tbody>
    </table>
  );
}

function Users() {
  const qc = useQueryClient();
  const u = useQuery({ queryKey: ["admin", "users"], queryFn: () => api<{ id: number; username: string; email: string; role: string; reputation: number; is_active: boolean }[]>("/admin/users") });
  const upd = useMutation({ mutationFn: ({ id, body }: { id: number; body: object }) => api(`/admin/users/${id}`, { method: "PUT", body }), onSuccess: () => qc.invalidateQueries({ queryKey: ["admin", "users"] }) });
  return (
    <table className="w-full text-sm">
      <thead className="border-b-2 border-ink"><tr><th className="py-2 text-start">المستخدم</th><th className="text-start">البريد</th><th className="text-start">السمعة</th><th className="text-start">الدور</th><th className="text-start">الحالة</th></tr></thead>
      <tbody className="divide-y divide-line">{u.data?.map((x) => (
        <tr key={x.id}>
          <td className="py-2 font-mono" dir="ltr">{x.username}</td><td dir="ltr" className="text-ink-soft">{x.email}</td><td>{x.reputation}</td>
          <td><select value={x.role} onChange={(e) => upd.mutate({ id: x.id, body: { role: e.target.value } })} className="rounded border border-line bg-white px-2 py-1">
            <option value="user">مستخدم</option><option value="moderator">مشرف</option><option value="admin">مدير</option></select></td>
          <td><button onClick={() => upd.mutate({ id: x.id, body: { is_active: !x.is_active } })} className={x.is_active ? "text-accepted" : "text-danger"}>{x.is_active ? "نشط" : "موقوف"}</button></td>
        </tr>
      ))}</tbody>
    </table>
  );
}

export function AdminPage() {
  const { user, loading } = useAuth();
  const [tab, setTab] = useState<(typeof TABS)[number]>(TABS[0]);
  if (loading) return <Spinner />;
  if (!user || user.role === "user") return <Navigate to="/" replace />;
  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">لوحة الإدارة</h1>
      <div role="tablist" className="flex gap-1 border-b border-line">
        {TABS.map((t) => <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)} className={`-mb-px border-b-2 px-4 py-2 text-sm ${tab === t ? "border-ink font-medium" : "border-transparent text-ink-soft"}`}>{t}</button>)}
      </div>
      {tab === "نظرة عامة" && <Overview />}{tab === "النماذج" && <Models />}{tab === "سجل البحث" && <Logs />}{tab === "المستخدمون" && <Users />}
    </div>
  );
}
