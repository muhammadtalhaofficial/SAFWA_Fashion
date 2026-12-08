import { useState } from 'react';
import { Lock, ShieldCheck, ShoppingBag, User } from 'lucide-react';
import { useRouter } from '../lib/router';
import { useCustomer } from '../lib/customerAuth';
import { useAdminAuth } from '../admin/auth';

type Role = 'customer' | 'admin';

export function SignIn() {
  const [role, setRole] = useState<Role>('customer');

  return (
    <div className="rise mx-auto max-w-md px-4 py-16 sm:px-6">
      <div className="text-center">
        <h1 className="display text-4xl text-[#1a1714]">Sign in to SAFWA</h1>
        <p className="mt-2 text-sm text-stone-500">Choose how you'd like to continue.</p>
      </div>

      {/* Role toggle */}
      <div className="mt-8 grid grid-cols-2 gap-2 rounded-sm border bg-[#f5f5f5] p-1 hairline">
        <RoleTab
          active={role === 'customer'}
          onClick={() => setRole('customer')}
          icon={ShoppingBag}
          label="Customer"
        />
        <RoleTab
          active={role === 'admin'}
          onClick={() => setRole('admin')}
          icon={ShieldCheck}
          label="Admin"
        />
      </div>

      <div className="mt-6">{role === 'customer' ? <CustomerForm /> : <AdminForm />}</div>
    </div>
  );
}

function RoleTab({
  active,
  onClick,
  icon: Icon,
  label,
}: {
  active: boolean;
  onClick: () => void;
  icon: typeof User;
  label: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex items-center justify-center gap-2 rounded-sm py-2.5 text-sm font-medium transition-colors ${
        active ? 'bg-[#1a1714] text-[#ffffff]' : 'text-stone-600 hover:text-[#1a1714]'
      }`}
    >
      <Icon className="h-4 w-4" />
      {label}
    </button>
  );
}

/* ----------------------------- Customer ----------------------------- */
function CustomerForm() {
  const { signIn, register } = useCustomer();
  const { navigate } = useRouter();
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [pass, setPass] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError('');
    const res =
      mode === 'register' ? await register(name, email, pass) : await signIn(email, pass);
    setBusy(false);
    if (res.ok) navigate('/shop/all');
    else setError(res.error || 'Something went wrong');
  };

  return (
    <form onSubmit={submit} className="rounded-sm border bg-white p-6 hairline">
      <p className="flex items-center gap-2 text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">
        <ShoppingBag className="h-4 w-4 text-[#1a1714]" />
        {mode === 'register' ? 'Create your account' : 'Welcome back'}
      </p>
      <p className="mt-1 text-xs text-stone-500">
        {mode === 'register'
          ? 'Sign up to save your bag, wishlist, orders and checkout details.'
          : 'Sign in to your SAFWA customer account.'}
      </p>

      {mode === 'register' && (
        <>
          <label className="mt-5 block text-xs font-medium text-stone-600" htmlFor="c-name">Name</label>
          <input
            id="c-name"
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            required
            placeholder="Jane Doe"
            className="mt-1.5 w-full border bg-white px-3 py-2.5 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
          />
        </>
      )}
      <label className="mt-4 block text-xs font-medium text-stone-600" htmlFor="c-email">Email</label>
      <input
        id="c-email"
        type="email"
        autoComplete="email"
        value={email}
        onChange={(e) => setEmail(e.target.value)}
        required
        placeholder="jane@example.com"
        className="mt-1.5 w-full border bg-white px-3 py-2.5 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
      />
      <label className="mt-4 block text-xs font-medium text-stone-600" htmlFor="c-pass">Password</label>
      <input
        id="c-pass"
        type="password"
        autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
        value={pass}
        onChange={(e) => setPass(e.target.value)}
        required
        minLength={6}
        placeholder={mode === 'register' ? 'At least 6 characters' : '••••••••'}
        className="mt-1.5 w-full border bg-white px-3 py-2.5 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
      />

      {error && <p className="mt-3 text-xs font-medium text-[#a4524a]">{error}</p>}

      <button
        type="submit"
        disabled={busy}
        className="mt-6 w-full bg-[#1a1714] py-3 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:opacity-60"
      >
        {busy ? 'Please wait…' : mode === 'register' ? 'Create account' : 'Sign in'}
      </button>

      <button
        type="button"
        onClick={() => {
          setMode((m) => (m === 'login' ? 'register' : 'login'));
          setError('');
        }}
        className="mt-3 w-full text-center text-[0.72rem] text-stone-500 hover:text-[#1a1714]"
      >
        {mode === 'register' ? 'Already have an account? Sign in' : 'New to SAFWA? Create an account'}
      </button>
    </form>
  );
}

/* ------------------------------ Admin ------------------------------ */
function AdminForm() {
  const { signIn } = useAdminAuth();
  const { navigate } = useRouter();
  const [user, setUser] = useState('');
  const [pass, setPass] = useState('');
  const [error, setError] = useState(false);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    const ok = await signIn(user, pass);
    setBusy(false);
    if (ok) navigate('/admin');
    else setError(true);
  };

  return (
    <form onSubmit={submit} className="rounded-sm border bg-white p-6 hairline">
      <p className="flex items-center gap-2 text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">
        <Lock className="h-4 w-4 text-[#1a1714]" /> Admin console
      </p>
      <p className="mt-1 text-xs text-stone-500">
        Sign in to manage products, orders, inventory and ML analytics.
      </p>

      <label className="mt-5 block text-xs font-medium text-stone-600" htmlFor="a-user">Username</label>
      <input
        id="a-user"
        type="text"
        autoComplete="username"
        value={user}
        onChange={(e) => {
          setUser(e.target.value);
          setError(false);
        }}
        placeholder="admin"
        className="mt-1.5 w-full border bg-white px-3 py-2.5 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
      />
      <label className="mt-4 block text-xs font-medium text-stone-600" htmlFor="a-pass">Password</label>
      <input
        id="a-pass"
        type="password"
        autoComplete="current-password"
        value={pass}
        onChange={(e) => {
          setPass(e.target.value);
          setError(false);
        }}
        placeholder="••••••••"
        className="mt-1.5 w-full border bg-white px-3 py-2.5 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
      />

      {error && (
        <p className="mt-3 text-xs font-medium text-[#a4524a]">Incorrect username or password.</p>
      )}

      <button
        type="submit"
        disabled={busy}
        className="mt-6 w-full bg-[#1a1714] py-3 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:opacity-60"
      >
        {busy ? 'Signing in…' : 'Enter admin console'}
      </button>
      <p className="mt-3 flex items-center justify-center gap-1.5 rounded-sm bg-[#f5f5f5] py-2 text-[0.7rem] text-stone-500">
        <ShieldCheck className="h-3.5 w-3.5 text-[#1a1714]" /> Demo access: username admin, password safwa2024
      </p>
    </form>
  );
}
