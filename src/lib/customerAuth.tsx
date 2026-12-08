// Customer accounts — real server-side auth.
//
// Sign-up / sign-in go to the backend (/api/customers/*), which stores accounts
// with PBKDF2-hashed passwords and issues a role-scoped session token. The token
// and the public profile (name, email) are kept in localStorage so the session
// persists across visits; the token is re-verified against /api/customers/me on
// load and dropped if invalid or expired.

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { apiBase, CUSTOMER_TOKEN_KEY } from './apiBase';

export interface Customer {
  name: string;
  email: string;
}

export interface AuthResult {
  ok: boolean;
  error?: string;
}

interface CustomerState {
  customer: Customer | null;
  isAuthed: boolean;
  signIn: (email: string, password: string) => Promise<AuthResult>;
  register: (name: string, email: string, password: string) => Promise<AuthResult>;
  signOut: () => void;
}

const CustomerContext = createContext<CustomerState | null>(null);
const PROFILE_KEY = 'safwa.customer.v1';

function loadProfile(): Customer | null {
  try {
    const raw = localStorage.getItem(PROFILE_KEY);
    return raw ? (JSON.parse(raw) as Customer) : null;
  } catch {
    return null;
  }
}

function store(token: string | null, customer: Customer | null) {
  try {
    if (token) localStorage.setItem(CUSTOMER_TOKEN_KEY, token);
    else localStorage.removeItem(CUSTOMER_TOKEN_KEY);
    if (customer) localStorage.setItem(PROFILE_KEY, JSON.stringify(customer));
    else localStorage.removeItem(PROFILE_KEY);
  } catch {
    /* ignore */
  }
}

export function CustomerAuthProvider({ children }: { children: ReactNode }) {
  const [customer, setCustomer] = useState<Customer | null>(loadProfile);

  // Re-verify a held token on load; drop the session if it is invalid/expired.
  useEffect(() => {
    let active = true;
    let token: string | null = null;
    try {
      token = localStorage.getItem(CUSTOMER_TOKEN_KEY);
    } catch {
      token = null;
    }
    if (!token) {
      if (customer) setCustomer(null);
      return;
    }
    fetch(`${apiBase()}/api/customers/me`, { headers: { Authorization: `Bearer ${token}` } })
      .then(async (res) => {
        if (!active) return;
        if (res.ok) {
          const data = (await res.json()) as { customer: Customer };
          setCustomer(data.customer);
          store(token, data.customer);
        } else {
          store(null, null);
          setCustomer(null);
        }
      })
      .catch(() => {
        /* backend offline — keep the cached profile so the UI still greets them */
      });
    return () => {
      active = false;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const handle = useCallback(async (path: string, body: object): Promise<AuthResult> => {
    try {
      const res = await fetch(`${apiBase()}${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) return { ok: false, error: data.detail || 'Something went wrong' };
      store(data.token, data.customer);
      setCustomer(data.customer);
      return { ok: true };
    } catch {
      return { ok: false, error: 'Could not reach the server — is the backend running?' };
    }
  }, []);

  const signIn = useCallback(
    (email: string, password: string) => handle('/api/customers/login', { email, password }),
    [handle],
  );
  const register = useCallback(
    (name: string, email: string, password: string) =>
      handle('/api/customers/register', { name, email, password }),
    [handle],
  );
  const signOut = useCallback(() => {
    store(null, null);
    setCustomer(null);
  }, []);

  const value = useMemo<CustomerState>(
    () => ({ customer, isAuthed: Boolean(customer), signIn, register, signOut }),
    [customer, signIn, register, signOut],
  );

  return <CustomerContext.Provider value={value}>{children}</CustomerContext.Provider>;
}

export function useCustomer(): CustomerState {
  const ctx = useContext(CustomerContext);
  if (!ctx) throw new Error('useCustomer must be used within a CustomerAuthProvider');
  return ctx;
}
