import type { ReactNode } from 'react';
import {
  BarChart3,
  BrainCircuit,
  LayoutDashboard,
  LineChart,
  LogOut,
  Package,
  PackagePlus,
  Receipt,
  SlidersHorizontal,
  Store,
} from 'lucide-react';
import { Link, useRouter } from '../lib/router';
import { useAdminAuth } from './auth';
import { Logo } from '../components/Logo';

const NAV = [
  { label: 'Overview', to: '/admin', icon: LayoutDashboard },
  { label: 'Forecast', to: '/admin/forecast', icon: LineChart },
  { label: 'Analytics', to: '/admin/analytics', icon: BarChart3 },
  { label: 'Models', to: '/admin/models', icon: BrainCircuit },
  { label: 'Inventory', to: '/admin/inventory', icon: Package },
  { label: 'Products', to: '/admin/products', icon: PackagePlus },
  { label: 'Orders', to: '/admin/orders', icon: Receipt },
  { label: 'Rules', to: '/admin/rules', icon: SlidersHorizontal },
];

export function AdminLayout({ children }: { children: ReactNode }) {
  const { path, navigate } = useRouter();
  const { signOut } = useAdminAuth();

  const handleSignOut = () => {
    signOut();
    navigate('/');
  };

  return (
    <div className="flex min-h-screen bg-[#ffffff] text-[#1a1714]">
      {/* Sidebar */}
      <aside className="hidden w-60 shrink-0 flex-col border-r bg-[#1b1a17] text-[#ffffff] lg:flex hairline">
        <div className="flex items-center gap-2 px-6 py-6">
          <Logo className="text-xl" />
          <span className="rounded-sm bg-white/10 px-1.5 py-0.5 text-[0.6rem] font-semibold uppercase tracking-wider text-stone-300">
            Admin
          </span>
        </div>

        <nav className="mt-2 flex-1 px-3">
          {NAV.map(({ label, to, icon: Icon }) => {
            const active = path === to;
            return (
              <Link
                key={to}
                to={to}
                className={`mb-1 flex items-center gap-3 rounded-sm px-3 py-2.5 text-sm transition-colors ${
                  active ? 'bg-white/10 font-medium text-white' : 'text-stone-400 hover:text-white'
                }`}
              >
                <Icon className="h-4 w-4" strokeWidth={1.5} />
                {label}
              </Link>
            );
          })}
        </nav>

        <div className="border-t border-white/10 px-3 py-4">
          <Link
            to="/"
            className="flex items-center gap-3 rounded-sm px-3 py-2.5 text-sm text-stone-400 transition-colors hover:text-white"
          >
            <Store className="h-4 w-4" strokeWidth={1.5} /> View storefront
          </Link>
          <button
            type="button"
            onClick={handleSignOut}
            className="flex w-full items-center gap-3 rounded-sm px-3 py-2.5 text-sm text-stone-400 transition-colors hover:text-white"
          >
            <LogOut className="h-4 w-4" strokeWidth={1.5} /> Sign out
          </button>
        </div>
      </aside>

      {/* Main */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Topbar */}
        <header className="flex items-center justify-between border-b bg-[#ffffff] px-5 py-4 hairline sm:px-8">
          <div className="flex items-center gap-3">
            <Logo className="text-lg lg:hidden" />
            <span className="eyebrow text-stone-500">Admin Console</span>
          </div>
          {/* Mobile nav */}
          <nav className="mx-3 flex min-w-0 flex-1 items-center gap-1 overflow-x-auto lg:hidden">
            {NAV.map(({ label, to }) => {
              const active = path === to;
              return (
                <Link
                  key={to}
                  to={to}
                  className={`shrink-0 whitespace-nowrap rounded-sm px-2.5 py-1.5 text-xs ${
                    active ? 'bg-[#1a1714] text-[#ffffff]' : 'text-stone-500'
                  }`}
                >
                  {label}
                </Link>
              );
            })}
          </nav>
          <div className="flex shrink-0 items-center gap-4">
            <Link
              to="/"
              aria-label="View storefront"
              className="flex items-center gap-1.5 text-xs font-medium text-stone-500 transition-colors hover:text-[#1a1714]"
            >
              <Store className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">View storefront</span>
            </Link>
            <button
              type="button"
              onClick={handleSignOut}
              aria-label="Sign out of admin"
              className="flex items-center gap-1.5 text-xs font-medium text-stone-500 transition-colors hover:text-[#1a1714]"
            >
              <LogOut className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Sign out</span>
            </button>
          </div>
        </header>

        <main className="flex-1 overflow-x-hidden px-5 py-7 sm:px-8">{children}</main>
      </div>
    </div>
  );
}
