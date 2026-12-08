// Admin sign-in gate — backed by server-side authentication.
//
// signIn posts to /api/admin/login; on success the backend returns a signed
// session token which is stored and sent on admin-protected API calls. The gate
// is authed while a valid token is held (re-verified against /api/admin/me on
// load). Credentials are checked on the server, not in the browser.

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { ADMIN_TOKEN_KEY, apiBase, authHeader } from '../lib/apiBase';

// Demo credentials shown on the login card (the real check is server-side).
const DEMO_USER = (import.meta.env.VITE_ADMIN_USER as string | undefined) || 'admin';
const DEMO_PASS = (import.meta.env.VITE_ADMIN_PASSCODE as string | undefined) || 'safwa2024';
const USING_DEFAULTS = !import.meta.env.VITE_ADMIN_PASSCODE;

interface AuthState {
  isAuthed: boolean;
  signIn: (user: string, pass: string) => Promise<boolean>;
  signOut: () => void;
  hint: { user: string; pass: string } | null;
}

const AuthContext = createContext<AuthState | null>(null);

function setToken(token: string | null) {
  try {
    if (token) sessionStorage.setItem(ADMIN_TOKEN_KEY, token);
    else sessionStorage.removeItem(ADMIN_TOKEN_KEY);
  } catch {
    /* ignore */
  }
}

export function AdminAuthProvider({ children }: { children: ReactNode }) {
  const [isAuthed, setAuthed] = useState<boolean>(() => {
    try {
      return Boolean(sessionStorage.getItem(ADMIN_TOKEN_KEY));
    } catch {
      return false;
    }
  });

  // Re-verify a held token against the server on load; drop it if invalid/expired.
  useEffect(() => {
    let active = true;
    if (!isAuthed) return;
    fetch(`${apiBase()}/api/admin/me`, { headers: authHeader() })
      .then((r) => {
        if (active && !r.ok) {
          setToken(null);
          setAuthed(false);
        }
      })
      .catch(() => {
        /* backend offline — keep the optimistic session so the console still opens */
      });
    return () => {
      active = false;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const signIn = useCallback(async (user: string, pass: string) => {
    try {
      const res = await fetch(`${apiBase()}/api/admin/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user, password: pass }),
      });
      if (!res.ok) return false;
      const data = (await res.json()) as { token?: string };
      if (!data.token) return false;
      setToken(data.token);
      setAuthed(true);
      return true;
    } catch {
      return false;
    }
  }, []);

  const signOut = useCallback(() => {
    setToken(null);
    setAuthed(false);
  }, []);

  const value = useMemo<AuthState>(
    () => ({
      isAuthed,
      signIn,
      signOut,
      hint: USING_DEFAULTS ? { user: DEMO_USER, pass: DEMO_PASS } : null,
    }),
    [isAuthed, signIn, signOut],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAdminAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAdminAuth must be used within an AdminAuthProvider');
  return ctx;
}
