import type { ApiErrorBody } from "../types";

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public fields: Record<string, string> = {}) {
    super(message);
  }
}

function csrf(): string | undefined {
  return document.cookie.split("; ").find((c) => c.startsWith("csrf_token="))?.split("=")[1];
}

const FRIENDLY: Record<string, string> = {
  invalid_credentials: "اسم المستخدم أو كلمة المرور غير صحيحة.",
  rate_limited: "طلبات كثيرة خلال دقيقة. انتظر قليلاً ثم أعد المحاولة.",
  unauthorized: "سجّل الدخول للمتابعة.",
  forbidden: "ليست لديك صلاحية لهذا الإجراء.",
  conflict: "اسم المستخدم أو البريد مستخدم مسبقاً.",
  model_not_ready: "نموذج البحث غير محمّل بعد. أعد المحاولة بعد لحظات.",
  own_post: "لا يمكنك التصويت على مشاركتك.",
  not_evaluated: "قيّم النموذج قبل تفعيله.",
};

export async function api<T>(path: string, opts: { method?: string; body?: unknown; form?: FormData } = {}): Promise<T> {
  const method = opts.method ?? (opts.body || opts.form ? "POST" : "GET");
  const headers: Record<string, string> = {};
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  const t = csrf();
  if (t && method !== "GET") headers["X-CSRF-Token"] = t;
  const res = await fetch(`/api/v1${path}`, {
    method, headers, credentials: "include",
    body: opts.form ?? (opts.body !== undefined ? JSON.stringify(opts.body) : undefined),
  });
  if (res.status === 204) return undefined as T;
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const e = (data as ApiErrorBody | null)?.error;
    const fields: Record<string, string> = {};
    e?.details?.errors?.forEach((x) => (fields[String(x.loc[x.loc.length - 1])] = x.msg));
    throw new ApiError(res.status, e?.code ?? "error", FRIENDLY[e?.code ?? ""] ?? e?.message ?? "حدث خطأ غير متوقع.", fields);
  }
  return data as T;
}
