import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { api } from "../services/api";
import type { User } from "../types";

interface AuthState {
  user: User | null; loading: boolean;
  login: (username: string, password: string) => Promise<void>;
  register: (username: string, email: string, password: string) => Promise<void>;
  logout: () => Promise<void>; refresh: () => Promise<void>;
}

const Ctx = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const refresh = async () => {
    try { setUser(await api<User>("/users/me")); } catch { setUser(null); }
  };
  useEffect(() => { refresh().finally(() => setLoading(false)); }, []);
  const login = async (username: string, password: string) => {
    const r = await api<{ user: User }>("/auth/login", { body: { username, password } });
    setUser(r.user);
  };
  const register = async (username: string, email: string, password: string) => {
    await api("/auth/register", { body: { username, email, password } });
    await login(username, password);
  };
  const logout = async () => { await api("/auth/logout", { method: "POST" }); setUser(null); };
  return <Ctx.Provider value={{ user, loading, login, register, logout, refresh }}>{children}</Ctx.Provider>;
}

export function useAuth() {
  const c = useContext(Ctx);
  if (!c) throw new Error("useAuth outside AuthProvider");
  return c;
}
