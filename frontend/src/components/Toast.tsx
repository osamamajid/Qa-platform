import { createContext, useCallback, useContext, useState, type ReactNode } from "react";

type Kind = "ok" | "error";
const Ctx = createContext<(msg: string, kind?: Kind) => void>(() => {});

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<{ id: number; msg: string; kind: Kind }[]>([]);
  const push = useCallback((msg: string, kind: Kind = "ok") => {
    const id = Date.now() + Math.random();
    setItems((x) => [...x.slice(-2), { id, msg, kind }]);
    setTimeout(() => setItems((x) => x.filter((i) => i.id !== id)), 3200);
  }, []);
  return (
    <Ctx.Provider value={push}>
      {children}
      <div role="status" aria-live="polite" className="pointer-events-none fixed bottom-5 start-1/2 z-50 flex -translate-x-1/2 flex-col items-center gap-2 rtl:translate-x-1/2">
        {items.map((t) => (
          <div key={t.id} className={`toast-in rounded px-4 py-2.5 text-sm text-white shadow-lg ${t.kind === "ok" ? "bg-ink" : "bg-danger"}`}>
            {t.kind === "ok" && <span className="me-2 text-accepted-wash">✓</span>}{t.msg}
          </div>
        ))}
      </div>
    </Ctx.Provider>
  );
}

export const useToast = () => useContext(Ctx);
