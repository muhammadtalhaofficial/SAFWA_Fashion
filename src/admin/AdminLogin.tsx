import { useState } from 'react';
import { ArrowLeft, Lock, ShieldCheck } from 'lucide-react';
import { Link } from '../lib/router';
import { useAdminAuth } from './auth';
import { Logo } from '../components/Logo';

export function AdminLogin() {
  const { signIn, hint } = useAdminAuth();
  const [user, setUser] = useState('');
  const [pass, setPass] = useState('');
  const [error, setError] = useState(false);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    const ok = await signIn(user, pass);
    setBusy(false);
    if (!ok) setError(true);
    // On success the gate re-renders into the console automatically.
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#1b1a17] px-4">
      <div className="w-full max-w-sm">
        {/* Brand */}
        <div className="mb-8 text-center">
          <p className="inline-flex items-center gap-2 text-[#ffffff]">
            <Logo className="text-2xl" />
            <span className="rounded-sm bg-white/10 px-1.5 py-0.5 text-[0.6rem] font-semibold uppercase tracking-wider text-stone-300">
              Admin
            </span>
          </p>
          <p className="mt-2 text-sm text-stone-400">Sign in to the admin console</p>
        </div>

        <form onSubmit={submit} className="rounded-sm bg-[#ffffff] p-7 shadow-2xl">
          <div className="mb-5 flex items-center gap-2 text-[#1a1714]">
            <Lock className="h-4 w-4" />
            <span className="text-sm font-semibold uppercase tracking-[0.12em]">Secure access</span>
          </div>

          <label className="block text-xs font-medium text-stone-600" htmlFor="admin-user">
            Username
          </label>
          <input
            id="admin-user"
            type="text"
            autoComplete="username"
            value={user}
            onChange={(e) => {
              setUser(e.target.value);
              setError(false);
            }}
            className="mt-1.5 mb-4 w-full border bg-white px-3 py-2.5 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
            placeholder="admin"
          />

          <label className="block text-xs font-medium text-stone-600" htmlFor="admin-pass">
            Password
          </label>
          <input
            id="admin-pass"
            type="password"
            autoComplete="current-password"
            value={pass}
            onChange={(e) => {
              setPass(e.target.value);
              setError(false);
            }}
            className="mt-1.5 w-full border bg-white px-3 py-2.5 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
            placeholder="••••••••"
          />

          {error && (
            <p className="mt-3 text-xs font-medium text-[#a4524a]">
              Incorrect username or password.
            </p>
          )}

          <button
            type="submit"
            disabled={busy}
            className="mt-6 w-full bg-[#1a1714] py-3 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:opacity-60"
          >
            {busy ? 'Signing in…' : 'Sign in'}
          </button>

          {hint && (
            <p className="mt-4 flex items-center justify-center gap-1.5 rounded-sm bg-[#f5f5f5] py-2 text-[0.7rem] text-stone-500">
              <ShieldCheck className="h-3.5 w-3.5 text-[#1a1714]" />
              Demo access: username {hint.user}, password {hint.pass}
            </p>
          )}
        </form>

        <Link
          to="/"
          className="mt-6 flex items-center justify-center gap-1.5 text-xs text-stone-400 transition-colors hover:text-stone-200"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to storefront
        </Link>
      </div>
    </div>
  );
}
