import { Link } from "react-router-dom";
import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode, TextareaHTMLAttributes } from "react";
import type { QuestionSummary } from "../types";
import { timeAgo } from "../hooks/format";

export function Button({ variant = "primary", className = "", ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "quiet" | "danger" }) {
  const v = {
    primary: "bg-teal text-white hover:bg-teal-dark disabled:bg-ink-faint",
    quiet: "border border-line bg-white text-ink hover:border-ink-soft",
    danger: "border border-danger/40 bg-white text-danger hover:bg-danger hover:text-white",
  }[variant];
  return <button {...p} className={`rounded px-4 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed ${v} ${className}`} />;
}

export function Field({ label, error, hint, ...p }: InputHTMLAttributes<HTMLInputElement> & { label: string; error?: string; hint?: string }) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-sm font-medium">{label}</span>
      <input {...p} aria-invalid={!!error}
        className={`w-full rounded border bg-white px-3 py-2.5 outline-none focus:border-teal focus:ring-2 focus:ring-teal/20 ${error ? "border-danger" : "border-line"}`} />
      {error ? <span className="mt-1 block text-sm text-danger">{error}</span> : hint && <span className="mt-1 block text-xs text-ink-faint">{hint}</span>}
    </label>
  );
}

export function TextArea({ label, error, ...p }: TextareaHTMLAttributes<HTMLTextAreaElement> & { label: string; error?: string }) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-sm font-medium">{label}</span>
      <textarea {...p} dir="auto" aria-invalid={!!error}
        className={`w-full rounded border bg-white px-3 py-2.5 leading-7 outline-none focus:border-teal focus:ring-2 focus:ring-teal/20 ${error ? "border-danger" : "border-line"}`} />
      {error && <span className="mt-1 block text-sm text-danger">{error}</span>}
    </label>
  );
}

export function TagChip({ name }: { name: string }) {
  return (
    <Link to={`/questions?tag=${encodeURIComponent(name)}`} dir="ltr"
      className="inline-block rounded-sm bg-teal-wash px-2 py-0.5 font-mono text-xs text-teal-dark hover:bg-teal hover:text-white">
      {name}
    </Link>
  );
}

export function Notice({ kind = "error", children }: { kind?: "error" | "info"; children: ReactNode }) {
  return (
    <div role={kind === "error" ? "alert" : "status"}
      className={`rounded border px-4 py-3 text-sm ${kind === "error" ? "border-danger/30 bg-danger/5 text-danger" : "border-teal/30 bg-teal-wash text-teal-dark"}`}>
      {children}
    </div>
  );
}

export function QuestionRow({ q }: { q: QuestionSummary }) {
  return (
    <li className="flex gap-5 border-b border-line py-4 last:border-0">
      <div className="flex w-20 shrink-0 flex-col items-end gap-1 text-xs text-ink-soft">
        <span>{q.votes_count} تصويت</span>
        <span className={q.has_accepted ? "rounded-sm bg-accepted px-1.5 text-white" : q.answers_count ? "rounded-sm border border-accepted px-1.5 text-accepted" : ""}>
          {q.answers_count} إجابة
        </span>
        <span className="text-ink-faint">{q.views_count} مشاهدة</span>
      </div>
      <div className="min-w-0 flex-1">
        <Link to={`/questions/${q.id}`} dir="auto" className="block font-medium text-teal-dark hover:text-teal">{q.title}</Link>
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          {q.tags.map((t) => <TagChip key={t.id} name={t.name} />)}
          <span className="ms-auto text-xs text-ink-faint">
            {q.author ? <Link to={`/users/${q.author.id}`} className="hover:text-teal">{q.author.username}</Link> : "مستخدم محذوف"} · {timeAgo(q.created_at)}
          </span>
        </div>
      </div>
    </li>
  );
}

export function VoteControl({ count, mine, onVote, disabled }: { count: number; mine: number; onVote: (v: 1 | -1) => void; disabled?: boolean }) {
  const btn = (v: 1 | -1, label: string, path: string) => (
    <button type="button" aria-label={label} aria-pressed={mine === v} disabled={disabled} onClick={() => onVote(v)}
      className={`grid h-9 w-9 place-items-center rounded-full border transition-colors disabled:opacity-40 ${mine === v ? "border-amber bg-amber text-white" : "border-line text-ink-soft hover:border-amber hover:text-amber"}`}>
      <svg viewBox="0 0 20 20" className="h-4 w-4" fill="currentColor"><path d={path} /></svg>
    </button>
  );
  return (
    <div className="flex flex-col items-center gap-1.5">
      {btn(1, "تصويت إيجابي", "M10 4l6 8H4z")}
      <span key={count} className="bump font-medium tabular-nums" aria-live="polite">{count}</span>
      {btn(-1, "تصويت سلبي", "M10 16L4 8h12z")}
    </div>
  );
}

export function Spinner({ label = "جارٍ التحميل" }: { label?: string }) {
  return <div role="status" className="py-10 text-center text-sm text-ink-faint">{label}…</div>;
}
