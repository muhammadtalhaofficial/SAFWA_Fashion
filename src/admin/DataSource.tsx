// "Where does this come from?" strip shown on every admin panel: which dataset the
// numbers are from, and which model (if any) produced them. SAFWA is a new store with no
// sales, fit or review history of its own yet, so its models learn from public datasets;
// each strip says so. A reader never has to guess whether a figure is learned, counted,
// a fixed rule, or a demo value.

import { Cpu, Database, Ruler, Calculator } from 'lucide-react';

export const DATASETS = {
  hm: {
    name: 'H&M purchases',
    detail: 'Kaggle · 31.8M purchases by 1.37M customers, Sep 2018 – Sep 2020',
    borrowed: 'sales',
  },
  rtr: {
    name: 'RentTheRunway rentals',
    detail: 'UCSD · 192,544 rentals with body measurements and whether the size fitted',
    borrowed: 'size-fit',
  },
  rtrReviews: {
    name: 'RentTheRunway reviews',
    detail: 'UCSD · written reviews with a 1–10 rating',
    borrowed: 'review',
  },
  retail: {
    name: 'Online Retail II',
    detail: 'UCI · every order of a UK online shop, Dec 2009 – Dec 2011',
    borrowed: 'customer-location',
  },
  store: {
    name: 'SAFWA catalogue',
    detail: 'SAFWA’s products and prices; the store has no sales history yet, so units sold and stock are demo figures',
    simulated: true,
  },
  orders: { name: 'SAFWA orders', detail: 'orders placed on this store’s checkout; no real payments' },
  storeReviews: { name: 'SAFWA reviews', detail: 'reviews shoppers wrote on this store' },
  adminProducts: { name: 'Admin-added products', detail: 'products created on this page, saved in this browser' },
} as const;

export type DatasetKey = keyof typeof DATASETS;

type Method =
  | { model: string } // a trained model
  | { count: string } // exact counting / aggregation, no model
  | { rule: string }; // fixed thresholds or arithmetic, no model

type Props = {
  data: DatasetKey | DatasetKey[];
  method: Method;
  /** Optional one-line plain-language note, e.g. "H&M's sales, not this store's". */
  note?: string;
  /** Use on dark panels. */
  dark?: boolean;
  className?: string;
};

export function DataSource({ data, method, note, dark = false, className = '' }: Props) {
  const keys = Array.isArray(data) ? data : [data];
  const sets = keys.map((k) => DATASETS[k]);
  const simulated = sets.some((s) => 'simulated' in s && s.simulated);
  // Public datasets standing in for data SAFWA does not have yet.
  const borrowed = sets.filter((s) => 'borrowed' in s);
  const borrowedNote = borrowed.length
    ? `SAFWA has no ${borrowed.map((s) => ('borrowed' in s ? s.borrowed : '')).join(' or ')} data of its own yet, ` +
      `so this uses the ${borrowed.map((s) => s.name).join(' and ')} dataset.`
    : null;

  const [Icon, label, value] =
    'model' in method
      ? [Cpu, 'Model', method.model]
      : 'count' in method
        ? [Calculator, 'Method', `No model · ${method.count}`]
        : [Ruler, 'Method', `No model · ${method.rule}`];

  const tone = dark
    ? 'border-white/15 bg-white/5 text-stone-300'
    : 'border-[#e5e5e5] bg-[#fafafa] text-stone-600';
  const strong = dark ? 'text-[#ffffff]' : 'text-[#1a1714]';
  const muted = dark ? 'text-stone-400' : 'text-stone-500';

  return (
    <div className={`flex flex-wrap items-start gap-x-6 gap-y-2 border px-3 py-2 text-xs ${tone} ${className}`}>
      <div className="flex min-w-0 items-start gap-2">
        <Database className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${muted}`} aria-hidden="true" />
        <p className="min-w-0">
          <span className={`mr-1.5 font-semibold uppercase tracking-wide ${muted}`}>Data</span>
          {sets.map((s, i) => (
            <span key={s.name}>
              {i > 0 && ' + '}
              <span className={`font-semibold ${strong}`}>{s.name}</span>
              <span className={muted}> ({s.detail})</span>
            </span>
          ))}
          {simulated && (
            <span
              className={`ml-2 inline-block border px-1.5 py-px text-[0.6rem] font-semibold uppercase tracking-wide ${
                dark ? 'border-white/30 text-[#ffffff]' : 'border-[#1a1714]/40 text-[#1a1714]'
              }`}
            >
              Demo figures
            </span>
          )}
        </p>
      </div>
      <div className="flex items-start gap-2">
        <Icon className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${muted}`} aria-hidden="true" />
        <p>
          <span className={`mr-1.5 font-semibold uppercase tracking-wide ${muted}`}>{label}</span>
          <span className={`font-semibold ${strong}`}>{value}</span>
        </p>
      </div>
      {borrowedNote && <p className={`basis-full ${muted}`}>{borrowedNote}</p>}
      {note && <p className={`basis-full ${muted}`}>{note}</p>}
    </div>
  );
}
