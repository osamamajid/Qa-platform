import { useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";
import { api, ApiError } from "../services/api";
import { Button, Field, Notice } from "../components/ui";

function Shell({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="mx-auto max-w-sm space-y-6 py-6">
      <h1 className="text-2xl font-bold">{title}</h1>
      {children}
    </div>
  );
}

export function LoginPage() {
  const { login } = useAuth();
  const nav = useNavigate();
  const [p] = useSearchParams();
  const [u, setU] = useState(""); const [pw, setPw] = useState(""); const [err, setErr] = useState(""); const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault(); setErr(""); setBusy(true);
    try { await login(u, pw); nav(p.get("next")?.startsWith("/") ? p.get("next")! : "/"); }
    catch (x) { setErr((x as ApiError).message); } finally { setBusy(false); }
  };
  return (
    <Shell title="تسجيل الدخول">
      <form onSubmit={submit} className="space-y-4">
        <Field label="اسم المستخدم أو البريد" value={u} onChange={(e) => setU(e.target.value)} autoComplete="username" dir="ltr" required />
        <Field label="كلمة المرور" type="password" value={pw} onChange={(e) => setPw(e.target.value)} autoComplete="current-password" dir="ltr" required />
        {err && <Notice>{err}</Notice>}
        <Button className="w-full" disabled={busy}>دخول</Button>
      </form>
      <div className="flex justify-between text-sm">
        <Link to="/register" className="text-teal hover:underline">إنشاء حساب</Link>
        <Link to="/reset-password" className="text-ink-soft hover:underline">نسيت كلمة المرور؟</Link>
      </div>
    </Shell>
  );
}

export function RegisterPage() {
  const { register } = useAuth();
  const nav = useNavigate();
  const [f, setF] = useState({ username: "", email: "", password: "" });
  const [errs, setErrs] = useState<Record<string, string>>({}); const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault(); setErrs({}); setBusy(true);
    try { await register(f.username, f.email, f.password); nav("/"); }
    catch (x) { const a = x as ApiError; setErrs({ ...a.fields, _: Object.keys(a.fields).length ? "" : a.message }); }
    finally { setBusy(false); }
  };
  const on = (k: keyof typeof f) => (e: React.ChangeEvent<HTMLInputElement>) => setF({ ...f, [k]: e.target.value });
  return (
    <Shell title="حساب جديد">
      <form onSubmit={submit} className="space-y-4">
        <Field label="اسم المستخدم" value={f.username} onChange={on("username")} dir="ltr" autoComplete="username"
          hint="حروف إنجليزية وأرقام و . _ -" error={errs.username && "3–40 حرفاً: حروف إنجليزية وأرقام و . _ -"} required />
        <Field label="البريد الإلكتروني" type="email" value={f.email} onChange={on("email")} dir="ltr" error={errs.email && "بريد غير صالح."} required />
        <Field label="كلمة المرور" type="password" value={f.password} onChange={on("password")} dir="ltr" autoComplete="new-password"
          hint="8 أحرف على الأقل، فيها حروف وأرقام" error={errs.password && "8 أحرف على الأقل، فيها حروف وأرقام."} required />
        {errs._ && <Notice>{errs._}</Notice>}
        <Button className="w-full" disabled={busy}>أنشئ الحساب</Button>
      </form>
      <p className="text-sm">لديك حساب؟ <Link to="/login" className="text-teal hover:underline">سجّل الدخول</Link></p>
    </Shell>
  );
}

export function ResetPasswordPage() {
  const [p] = useSearchParams();
  const token = p.get("token");
  const [email, setEmail] = useState(""); const [pw, setPw] = useState(""); const [msg, setMsg] = useState(""); const [err, setErr] = useState("");
  const submit = async (e: FormEvent) => {
    e.preventDefault(); setErr("");
    try {
      if (token) { await api("/auth/password-reset/confirm", { body: { token, new_password: pw } }); setMsg("تم تغيير كلمة المرور. يمكنك الدخول الآن."); }
      else { await api("/auth/password-reset/request", { body: { email } }); setMsg("إذا كان البريد مسجلاً فستصلك رسالة فيها رابط صالح لمدة 30 دقيقة."); }
    } catch (x) { setErr((x as ApiError).message); }
  };
  return (
    <Shell title={token ? "كلمة مرور جديدة" : "استعادة كلمة المرور"}>
      {msg ? <Notice kind="info">{msg}</Notice> : (
        <form onSubmit={submit} className="space-y-4">
          {token ? <Field label="كلمة المرور الجديدة" type="password" value={pw} onChange={(e) => setPw(e.target.value)} dir="ltr" required />
            : <Field label="البريد الإلكتروني" type="email" value={email} onChange={(e) => setEmail(e.target.value)} dir="ltr" required />}
          {err && <Notice>{err}</Notice>}
          <Button className="w-full">{token ? "احفظ كلمة المرور" : "أرسل رابط الاستعادة"}</Button>
        </form>
      )}
    </Shell>
  );
}
