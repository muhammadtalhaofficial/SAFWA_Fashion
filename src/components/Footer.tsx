import { Link } from '../lib/router';
import { Logo } from './Logo';

const COLUMNS: { title: string; links: { label: string; to: string }[] }[] = [
  {
    title: 'Shop',
    links: [
      { label: 'New In', to: '/shop/new' },
      { label: 'Women', to: '/shop/women' },
      { label: 'Men', to: '/shop/men' },
      { label: 'Accessories', to: '/shop/accessories' },
    ],
  },
  {
    title: 'AI Studio',
    links: [
      { label: 'Try Virtually', to: '/try-virtually' },
      { label: 'Find My Size', to: '/shop/new' },
      { label: 'Colour & Outfit Match', to: '/shop/all' },
    ],
  },
  {
    title: 'Service',
    links: [
      { label: 'Shipping', to: '/' },
      { label: 'Returns', to: '/' },
      { label: 'Contact', to: '/' },
    ],
  },
];

export function Footer() {
  return (
    <footer className="border-t bg-[#1a1714] text-[#ffffff] hairline">
      <div className="mx-auto max-w-[1440px] px-4 py-14 sm:px-6 lg:px-10">
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-[1.4fr_repeat(3,1fr)]">
          <div>
            <Logo className="text-3xl" />
            <p className="mt-4 max-w-xs text-sm leading-relaxed text-stone-400">
              Timeless design, modern essence. A premium capsule with AI fit, styling and
              virtual try-on built in.
            </p>
            <p className="eyebrow mt-6 text-stone-500">ML-First Fashion</p>
          </div>

          {COLUMNS.map((col) => (
            <div key={col.title}>
              <p className="eyebrow text-stone-500">{col.title}</p>
              <ul className="mt-4 space-y-2.5">
                {col.links.map((l) => (
                  <li key={l.label}>
                    <Link
                      to={l.to}
                      className="text-sm text-stone-300 transition-colors hover:text-white"
                    >
                      {l.label}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        <div className="mt-12 flex flex-col items-start justify-between gap-3 border-t border-white/10 pt-6 text-xs text-stone-500 sm:flex-row sm:items-center">
          <span>© {new Date().getFullYear()} SAFWA. All rights reserved.</span>
          <div className="flex items-center gap-5">
            <Link to="/admin" className="font-mono text-stone-500 transition-colors hover:text-white">
              Admin
            </Link>
            <span className="font-mono">Spring Summer 2026</span>
          </div>
        </div>
      </div>
    </footer>
  );
}
