import { useState, type FormEvent } from "react";
import { Link, NavLink, Outlet, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { useAuth } from "../contexts/AuthContext";
import { api } from "../services/api";

function Logo() {
  return (
    <Link to="/" className="flex items-center gap-2.5" aria-label="الصفحة الرئيسية">
      <svg viewBox="0 0 32 32" className="h-8 w-8" aria-hidden>
        <rect width="32" height="32" rx="7" fill="#0E7C86" />
        <path d="M9 11h14M9 16h9M9 21h5" stroke="#F5F7F7" strokeWidth="2.4" strokeLinecap="round" />
        <circle cx="22.5" cy="20.5" r="3.6" fill="none" stroke="#C9821B" strokeWidth="2.2" />
      </svg>
      <span className="text-lg font-bold tracking-tight">مرجع</span>
    </Link>
  );
}

function Notifications() {
  const { data } = useQuery({ queryKey: ["notifications"], queryFn: () => api<{ unread: number }>("/notifications"), refetchInterval: 60000 });
  return (
    <Link to="/notifications" className="relative rounded p-2 text-paper/80 hover:text-paper" aria-label={`الإشعارات${data?.unread ? `: ${data.unread} غير مقروءة` : ""}`}>
      <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M6 17V11a6 6 0 1112 0v6l1.5 2h-15zM10 21h4" /></svg>
      {!!data?.unread && <span className="absolute -top-0.5 end-0 rounded-full bg-amber px-1.5 text-[10px] font-bold text-white">{data.unread}</span>}
    </Link>
  );
}

export function AppLayout() {
  const { user, logout } = useAuth();
  const nav = useNavigate();
  const [q, setQ] = useState("");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (q.trim()) nav(`/search?q=${encodeURIComponent(q.trim())}`);
  };
  const link = ({ isActive }: { isActive: boolean }) => `text-sm ${isActive ? "text-paper" : "text-paper/70 hover:text-paper"}`;
  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:start-2 focus:top-2 focus:z-50 focus:rounded focus:bg-white focus:p-2">تخطَّ إلى المحتوى</a>
      <header className="bg-ink text-paper">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-3 px-4 py-3">
          <div className="text-paper [&_span]:text-paper"><Logo /></div>
          <nav className="flex gap-5">
            <NavLink to="/questions" className={link}>الأسئلة</NavLink>
            <NavLink to="/search" className={link}>البحث الذكي</NavLink>
            {user && (user.role === "admin" || user.role === "moderator") && <NavLink to="/admin" className={link}>الإدارة</NavLink>}
          </nav>
          <form onSubmit={submit} role="search" className="order-last w-full sm:order-none sm:w-auto sm:flex-1">
            <input value={q} onChange={(e) => setQ(e.target.value)} dir="auto" aria-label="ابحث في الأسئلة"
              placeholder="اكتب مشكلتك بكلماتك… بالعربي أو English"
              className="w-full rounded bg-white/10 px-3 py-2 text-sm text-paper placeholder:text-paper/50 outline-none focus:bg-white focus:text-ink" />
          </form>
          <div className="ms-auto flex items-center gap-3">
            <Link to="/ask" className="rounded bg-amber px-3 py-1.5 text-sm font-medium text-white hover:brightness-110">اطرح سؤالاً</Link>
            {user ? (
              <>
                <Notifications />
                <Link to={`/users/${user.id}`} className="text-sm text-paper/90 hover:text-paper">{user.username} <span className="text-amber">{user.reputation}</span></Link>
                <button onClick={() => logout().then(() => nav("/"))} className="text-sm text-paper/60 hover:text-paper">خروج</button>
              </>
            ) : (
              <>
                <Link to="/login" className="text-sm text-paper/80 hover:text-paper">دخول</Link>
                <Link to="/register" className="rounded border border-paper/30 px-3 py-1.5 text-sm hover:border-paper">حساب جديد</Link>
              </>
            )}
          </div>
        </div>
      </header>
      <main id="main" className="mx-auto max-w-6xl px-4 py-8"><Outlet /></main>
      <footer className="border-t border-line py-6 text-center text-xs text-ink-faint">
        خط البحث: <span dir="ltr" className="font-mono">BM25 + TF-IDF → Siamese → LightGBM LambdaMART</span>
      </footer>
    </div>
  );
}
