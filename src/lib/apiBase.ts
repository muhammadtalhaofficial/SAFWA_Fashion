// Shared API base + admin token helpers (no React, no circular imports).

export const ADMIN_TOKEN_KEY = 'safwa.admin.token.v1';
export const CUSTOMER_TOKEN_KEY = 'safwa.customer.token.v1';

export function apiBase(): string {
  let override: string | null = null;
  try {
    override = typeof window !== 'undefined' ? window.localStorage.getItem('safwa.apiBase') : null;
  } catch {
    override = null;
  }
  const base =
    override || (import.meta.env.VITE_API_BASE as string | undefined) || 'http://localhost:8000';
  return base.replace(/\/$/, '');
}

/** The current admin session token, if signed in. */
export function adminToken(): string | null {
  try {
    return sessionStorage.getItem(ADMIN_TOKEN_KEY);
  } catch {
    return null;
  }
}

/** Authorization header for admin-protected calls (empty when signed out). */
export function authHeader(): Record<string, string> {
  const t = adminToken();
  return t ? { Authorization: `Bearer ${t}` } : {};
}

/** The current customer session token, if signed in. */
export function customerToken(): string | null {
  try {
    return localStorage.getItem(CUSTOMER_TOKEN_KEY);
  } catch {
    return null;
  }
}

/** Authorization header for the signed-in customer (empty when signed out). */
export function customerAuthHeader(): Record<string, string> {
  const t = customerToken();
  return t ? { Authorization: `Bearer ${t}` } : {};
}
