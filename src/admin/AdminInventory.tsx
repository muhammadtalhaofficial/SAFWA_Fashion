import { useMemo, useState } from 'react';
import { PRODUCTS } from '../data/products';
import type { AlertAction } from '../api/safwa';
import { classify, sellThrough } from '../data/rules';
import { compactNum, money } from '../lib/format';
import { ProductMedia } from '../components/ProductMedia';
import { DataSource } from './DataSource';

const ACTION_STYLE: Record<AlertAction, { bg: string; fg: string }> = {
  Reorder: { bg: '#f1f1f1', fg: '#1a1714' },
  Markdown: { bg: '#e5e5e5', fg: '#1a1714' },
  Hold: { bg: '#f5f5f5', fg: '#737373' },
};

type Row = {
  id: string;
  name: string;
  category: string;
  price: number;
  unitsSold: number;
  onHand: number;
  revenue: number;
  st: number;
  action: AlertAction;
  product: (typeof PRODUCTS)[number];
};

type SortKey = 'name' | 'revenue' | 'unitsSold' | 'onHand' | 'st';

export function AdminInventory() {
  const [filter, setFilter] = useState<'all' | AlertAction>('all');
  const [sort, setSort] = useState<SortKey>('revenue');

  const rows: Row[] = useMemo(() => {
    const base = PRODUCTS.map((p) => {
      const st = sellThrough(p);
      return {
        id: p.id,
        name: p.name,
        category: p.category,
        price: p.priceUsd,
        unitsSold: p.unitsSold,
        onHand: p.onHand,
        revenue: p.unitsSold * p.priceUsd,
        st,
        action: classify(st),
        product: p,
      };
    });
    const filtered = filter === 'all' ? base : base.filter((r) => r.action === filter);
    return filtered.sort((a, b) => {
      if (sort === 'name') return a.name.localeCompare(b.name);
      return (b[sort] as number) - (a[sort] as number);
    });
  }, [filter, sort]);

  const counts = useMemo(() => {
    const c = { Reorder: 0, Markdown: 0, Hold: 0 } as Record<AlertAction, number>;
    PRODUCTS.forEach((p) => (c[classify(sellThrough(p))] += 1));
    return c;
  }, []);

  return (
    <div className="rise mx-auto max-w-[1200px]">
      <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">Inventory</h1>
      <p className="mt-1 text-sm text-stone-500">
        Every SAFWA product with its units sold, stock and the action the inventory rules give it.
      </p>
      <DataSource className="mt-4" data="store" method={{ rule: 'sell-through = sold ÷ (sold + in stock); 80% or more → Reorder, 40% or less → Markdown, otherwise Hold' }} />

      {/* Filters */}
      <div className="mt-6 flex flex-wrap items-center gap-2">
        {(['all', 'Reorder', 'Markdown', 'Hold'] as const).map((f) => (
          <button
            key={f}
            type="button"
            onClick={() => setFilter(f)}
            className={`border px-3 py-1.5 text-xs font-medium transition-colors hairline ${
              filter === f ? 'border-[#1a1714] bg-[#1a1714] text-[#ffffff]' : 'bg-white text-[#1a1714] hover:border-[#1a1714]'
            }`}
          >
            {f === 'all' ? `All (${PRODUCTS.length})` : `${f} (${counts[f]})`}
          </button>
        ))}
        <div className="ml-auto flex items-center gap-2 text-xs text-stone-500">
          <span>Sort</span>
          <select
            value={sort}
            onChange={(e) => setSort(e.target.value as SortKey)}
            className="border bg-white px-2 py-1.5 text-xs hairline focus:outline-none"
          >
            <option value="revenue">Revenue</option>
            <option value="unitsSold">Units sold</option>
            <option value="onHand">On hand</option>
            <option value="st">Sell-through</option>
            <option value="name">Name</option>
          </select>
        </div>
      </div>

      {/* Table */}
      <div className="mt-5 overflow-x-auto border bg-white hairline">
        <table className="w-full min-w-[720px] text-sm">
          <thead>
            <tr className="border-b bg-[#f5f5f5] text-left text-xs uppercase tracking-wider text-stone-500 hairline">
              <th className="px-4 py-3 font-medium">Style</th>
              <th className="px-4 py-3 font-medium">Category</th>
              <th className="px-4 py-3 text-right font-medium">Price</th>
              <th className="px-4 py-3 text-right font-medium">Units sold</th>
              <th className="px-4 py-3 text-right font-medium">On hand</th>
              <th className="px-4 py-3 text-right font-medium">Revenue</th>
              <th className="px-4 py-3 font-medium">Sell-through</th>
              <th className="px-4 py-3 font-medium">Action</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const style = ACTION_STYLE[r.action];
              return (
                <tr key={r.id} className="border-b last:border-b-0 hairline">
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-3">
                      <div className="h-10 w-9 shrink-0 overflow-hidden bg-[#e5e5e5]">
                        <ProductMedia product={r.product} />
                      </div>
                      <span className="font-medium text-[#1a1714]">{r.name}</span>
                    </div>
                  </td>
                  <td className="px-4 py-3 text-stone-500">{r.category}</td>
                  <td className="px-4 py-3 text-right tabular-nums">{money(r.price)}</td>
                  <td className="px-4 py-3 text-right tabular-nums">{compactNum(r.unitsSold)}</td>
                  <td className="px-4 py-3 text-right tabular-nums">{compactNum(r.onHand)}</td>
                  <td className="px-4 py-3 text-right tabular-nums">{money(r.revenue)}</td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 w-20 overflow-hidden rounded-full bg-[#e5e5e5]">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.round(r.st * 100)}%`,
                            backgroundColor: style.fg,
                          }}
                        />
                      </div>
                      <span className="text-xs tabular-nums text-stone-500">{Math.round(r.st * 100)}%</span>
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <span
                      className="px-2 py-0.5 text-[0.68rem] font-semibold"
                      style={{ backgroundColor: style.bg, color: style.fg }}
                    >
                      {r.action}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <p className="mt-6 text-xs text-stone-400">
        Actions follow the inventory rules — adjust the thresholds under{' '}
        <span className="font-medium text-stone-600">Rules</span>. Units sold and revenue are the
        season-to-date figures that feed the demand model.
      </p>
    </div>
  );
}
