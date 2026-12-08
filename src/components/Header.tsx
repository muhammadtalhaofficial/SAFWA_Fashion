import { useEffect, useState } from 'react';
import { Heart, LogOut, Menu, Search, ShoppingBag, User, X } from 'lucide-react';
import { Link, useRouter } from '../lib/router';
import { useCart } from '../lib/cart';
import { useWishlist } from '../lib/wishlist';
import { useCustomer } from '../lib/customerAuth';
import { Logo } from './Logo';

const NAV: { label: string; to: string; accent?: boolean }[] = [
  { label: 'New In', to: '/shop/new' },
  { label: 'Men', to: '/shop/men' },
  { label: 'Women', to: '/shop/women' },
  { label: 'Accessories', to: '/shop/accessories' },
  { label: 'Try Virtually', to: '/try-virtually', accent: true },
];

export function Header() {
  const { count, open } = useCart();
  const { count: wishCount } = useWishlist();
  const { customer, signOut } = useCustomer();
  const { path } = useRouter();
  const firstName = customer?.name?.split(' ')[0];
  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    setMobileOpen(false);
  }, [path]);

  // On the home page the header floats transparently over the hero video
  // until the visitor scrolls, then turns solid white.
  const overlay = path === '/' && !scrolled && !mobileOpen;
  const tone = overlay ? 'text-white' : 'text-[#1a1714]';
  const muted = overlay ? 'text-white/85 hover:text-white' : 'text-stone-600 hover:text-[#1a1714]';
  const badge = overlay ? 'bg-white text-[#1a1714]' : 'bg-[#1a1714] text-white';

  return (
    <header
      className={`sticky top-0 z-40 transition-colors duration-300 ${
        overlay ? 'bg-transparent' : 'border-b bg-white/95 shadow-[0_1px_0_rgba(26,23,20,0.04)] backdrop-blur hairline'
      }`}
    >
      <div className="mx-auto grid h-16 max-w-[1600px] grid-cols-[1fr_auto_1fr] items-center px-4 sm:px-6 lg:px-10">
        {/* Left: menu toggle (mobile) + nav (desktop) */}
        <div className="flex items-center">
          <button
            type="button"
            aria-label={mobileOpen ? 'Close menu' : 'Open menu'}
            aria-expanded={mobileOpen}
            className={`lg:hidden ${tone}`}
            onClick={() => setMobileOpen((v) => !v)}
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
          <nav className="hidden items-center gap-6 lg:flex">
            {NAV.map((item) => {
              const active = path === item.to || path.startsWith(item.to + '/');
              return (
                <Link
                  key={item.label}
                  to={item.to}
                  className={`group relative flex items-center gap-1 text-[0.76rem] font-semibold uppercase tracking-[0.12em] transition-colors ${
                    active || item.accent ? tone : muted
                  }`}
                >
                  {item.label}
                  <span
                    className={`absolute -bottom-1 left-0 h-px transition-all ${overlay ? 'bg-white' : 'bg-[#1a1714]'} ${
                      active ? 'w-full' : 'w-0 group-hover:w-full'
                    }`}
                  />
                </Link>
              );
            })}
          </nav>
        </div>

        {/* Centre: logo */}
        <Link
          to="/"
          aria-label="SAFWA home"
          className={`select-none transition-colors ${tone}`}
        >
          <Logo className="text-2xl sm:text-[1.8rem]" />
        </Link>

        {/* Right icons */}
        <div className="flex items-center justify-end gap-4 sm:gap-5">
          <Link to="/shop/all" aria-label="Search" className={`hidden sm:block ${muted}`}>
            <Search className="h-[1.15rem] w-[1.15rem]" />
          </Link>
          <Link to="/wishlist" aria-label={`Wishlist, ${wishCount} items`} className={`relative ${muted}`}>
            <Heart className={`h-[1.15rem] w-[1.15rem] ${wishCount > 0 ? 'fill-current' : ''}`} />
            {wishCount > 0 && (
              <span className={`absolute -right-2 -top-2 flex h-4 min-w-4 items-center justify-center rounded-full px-1 text-[0.6rem] font-semibold tabular-nums ${badge}`}>
                {wishCount}
              </span>
            )}
          </Link>
          {customer ? (
            <div className="flex items-center gap-2">
              <Link
                to="/orders"
                aria-label="My orders"
                className={`hidden text-xs font-semibold transition-colors sm:inline ${muted}`}
              >
                Hi, {firstName}
              </Link>
              <button
                type="button"
                onClick={signOut}
                aria-label="Sign out"
                title={`Sign out ${customer.name}`}
                className={`flex items-center transition-colors ${muted}`}
              >
                <LogOut className="h-[1.15rem] w-[1.15rem]" />
              </button>
            </div>
          ) : (
            <Link to="/signin" aria-label="Sign in" className={`flex items-center gap-1.5 ${muted}`}>
              <User className="h-[1.15rem] w-[1.15rem]" />
              <span className="hidden text-[0.76rem] font-semibold uppercase tracking-[0.1em] sm:inline">
                Sign in
              </span>
            </Link>
          )}
          <button type="button" aria-label={`Bag, ${count} items`} onClick={open} className={`relative ${tone}`}>
            <ShoppingBag className="h-[1.2rem] w-[1.2rem]" />
            {count > 0 && (
              <span className={`absolute -right-2 -top-2 flex h-4 min-w-4 items-center justify-center rounded-full px-1 text-[0.6rem] font-semibold tabular-nums ${badge}`}>
                {count}
              </span>
            )}
          </button>
        </div>
      </div>

      {/* Mobile nav */}
      {mobileOpen && (
        <nav className="border-t bg-white px-4 pb-4 pt-2 lg:hidden hairline">
          {NAV.map((item) => (
            <Link
              key={item.label}
              to={item.to}
              className="flex items-center gap-2 border-b py-3 text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714] last:border-b-0 hairline"
            >
              {item.label}
            </Link>
          ))}
        </nav>
      )}
    </header>
  );
}
