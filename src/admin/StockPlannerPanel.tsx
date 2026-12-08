import { useEffect, useMemo, useState } from 'react';
import { getStockPlan, planStock, type StockPlan, type StockPlanRow, type StockRisk } from '../api/safwa';
import { getProduct } from '../data/products';
import { compactNum } from '../lib/format';
import { ProductMedia } from '../components/ProductMedia';
import { DataSource } from './DataSource';

const signedPct = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v * 100).toFixed(1)}%`;

const RISK: Record<StockRisk, { label: string; cls: string; help: string }> = {
  'stock-out': {
    label: 'Will run out',
    cls: 'border-[#1a1714] bg-[#1a1714] text-[#ffffff]',
    help: 'Current stock is below the predicted sales.',
  },
  tight: {
    label: 'Tight',
    cls: 'border-[#1a1714] text-[#1a1714]',
    help: 'Stock covers the prediction but not the safety buffer.',
  },
  covered: {
    label: 'Covered',
    cls: 'border-[#d4d4d4] text-stone-500',
    help: 'Stock covers the prediction and the safety buffer.',
  },
};

/** Per-product stock planner. SAFWA has no per-product sales history yet, so it applies
 *  the trained per-category demand model (H&M) to each product's sales: predicted next
 *  month, a safety buffer sized by the model's measured error, and the units to order. */
export function StockPlannerPanel() {
  const [plan, setPlan] = useState<StockPlan | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [showAll, setShowAll] = useState(false);

  useEffect(() => {
    let active = true;
    getStockPlan().then((r) => {
      if (!active) return;
      setPlan(r);
      setLoaded(true);
    });
    return () => {
      active = false;
    };
  }, []);

  const rows = useMemo(() => {
    if (!plan) return [];
    return showAll ? plan.products : plan.products.filter((r) => r.risk !== 'covered');
  }, [plan, showAll]);

  const atRisk = plan ? plan.products.filter((r) => r.risk !== 'covered').length : 0;
  const toOrder = plan ? plan.products.reduce((s, r) => s + r.unitsToOrder, 0) : 0;

  return (
    <section className="mt-10">
      <h2 className="text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">
        Stock planner · how much to hold next month
      </h2>
      <p className="mt-1 max-w-3xl text-sm text-stone-500">
        For each product: how many it will sell next month, how many to keep in stock so it does not sell out, and
        how many to order now. Pick a product below and type in your own numbers to try it.
      </p>
      <DataSource
        className="mt-3"
        data={['hm', 'store']}
        method={{ model: plan ? `${plan.model} · one forecast per category` : 'Gradient Boosting + seasonal naive' }}
        note={
          'How it works: take the product’s sales last month, apply its category’s forecast change from the ' +
          'trained model, then add a safety buffer equal to the model’s average miss for that category in testing.'
        }
      />

      {loaded && !plan ? (
        <p className="mt-4 border bg-white px-4 py-6 text-sm text-stone-500 hairline">
          The stock planner needs the backend and the trained category model
          (ml/models/demand_by_category/train.py).
        </p>
      ) : (
        <>
          <Calculator plan={plan} />

          <div className="mt-6 flex flex-wrap items-end justify-between gap-3">
            <p className="text-sm text-stone-600">
              {plan ? (
                <>
                  <span className="font-semibold text-[#1a1714]">{atRisk}</span> of {plan.products.length} products
                  need stock for next month ·{' '}
                  <span className="font-semibold text-[#1a1714]">{compactNum(toOrder)}</span> units to order in total
                </>
              ) : (
                'Loading…'
              )}
            </p>
            <label className="flex cursor-pointer items-center gap-2 text-xs text-stone-600">
              <input
                type="checkbox"
                checked={showAll}
                onChange={(e) => setShowAll(e.target.checked)}
                className="h-4 w-4 accent-[#1a1714]"
              />
              Show products that are covered too
            </label>
          </div>

          <div className="mt-3 overflow-x-auto border bg-white hairline">
            <table className="w-full min-w-[900px] text-sm">
              <thead>
                <tr className="border-b bg-[#f5f5f5] text-left text-xs uppercase tracking-wider text-stone-500 hairline">
                  <th className="px-4 py-3 font-medium">Product</th>
                  <th className="px-4 py-3 text-right font-medium">Sold last month</th>
                  <th className="px-4 py-3 text-right font-medium">Category forecast</th>
                  <th className="px-4 py-3 text-right font-medium">Predicted next month</th>
                  <th className="px-4 py-3 text-right font-medium">+ Safety</th>
                  <th className="px-4 py-3 text-right font-medium">Keep in stock</th>
                  <th className="px-4 py-3 text-right font-medium">In stock</th>
                  <th className="px-4 py-3 text-right font-medium">Order now</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                </tr>
              </thead>
              <tbody>
                {!plan &&
                  Array.from({ length: 4 }).map((_, i) => (
                    <tr key={i} className="border-b last:border-b-0 hairline">
                      <td colSpan={9} className="px-4 py-3">
                        <div className="h-8 animate-pulse bg-[#f5f5f5]" />
                      </td>
                    </tr>
                  ))}
                {rows.map((r) => (
                  <PlanRow key={r.productId} r={r} />
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-xs text-stone-400">
            Sold last month and in-stock counts are demo figures (sales over the past year ÷ 12). Keep in stock =
            predicted + safety, rounded up. Order now = keep in stock − in stock.
          </p>
        </>
      )}
    </section>
  );
}

function PlanRow({ r }: { r: StockPlanRow }) {
  const product = getProduct(r.productId);
  return (
    <tr className="border-b last:border-b-0 hairline">
      <td className="px-4 py-3">
        <div className="flex items-center gap-3">
          <div className="h-10 w-9 shrink-0 overflow-hidden bg-[#e5e5e5]">
            {product && <ProductMedia product={product} />}
          </div>
          <div className="min-w-0">
            <p className="font-medium text-[#1a1714]">{r.name}</p>
            <p className="text-xs text-stone-500">{r.category}</p>
          </div>
        </div>
      </td>
      <td className="px-4 py-3 text-right tabular-nums">{compactNum(r.lastMonthUnits)}</td>
      <td className="px-4 py-3 text-right tabular-nums text-stone-600">{signedPct(r.categoryChange)}</td>
      <td className="px-4 py-3 text-right tabular-nums">{compactNum(r.predictedUnits)}</td>
      <td className="px-4 py-3 text-right tabular-nums text-stone-600">+{compactNum(r.safetyUnits)}</td>
      <td className="px-4 py-3 text-right font-semibold tabular-nums text-[#1a1714]">
        {compactNum(r.recommendedStock)}
      </td>
      <td className="px-4 py-3 text-right tabular-nums">{compactNum(r.onHand)}</td>
      <td className="px-4 py-3 text-right tabular-nums">
        {r.unitsToOrder > 0 ? (
          <span className="font-semibold text-[#1a1714]">+{compactNum(r.unitsToOrder)}</span>
        ) : (
          <span className="text-stone-400">—</span>
        )}
      </td>
      <td className="px-4 py-3">
        <RiskTag risk={r.risk} />
      </td>
    </tr>
  );
}

function RiskTag({ risk }: { risk: StockRisk }) {
  const r = RISK[risk];
  return (
    <span title={r.help} className={`inline-block whitespace-nowrap border px-2 py-0.5 text-[0.7rem] font-semibold ${r.cls}`}>
      {r.label}
    </span>
  );
}

/* Try one product with your own numbers. */
function Calculator({ plan }: { plan: StockPlan | null }) {
  const products = plan?.products ?? [];
  const [productId, setProductId] = useState('');
  const [sold, setSold] = useState('');
  const [stock, setStock] = useState('');
  const [result, setResult] = useState<StockPlanRow | null>(null);

  // Default to the first trousers product (the example most people ask about).
  useEffect(() => {
    if (!productId && products.length) {
      const first = products.find((p) => p.category === 'Trousers') ?? products[0];
      setProductId(first.productId);
    }
  }, [products, productId]);

  const base = products.find((p) => p.productId === productId) ?? null;

  useEffect(() => {
    if (!productId) return;
    const soldN = sold.trim() === '' ? undefined : Number(sold);
    const stockN = stock.trim() === '' ? undefined : Number(stock);
    if ((soldN !== undefined && !(soldN >= 0)) || (stockN !== undefined && !(stockN >= 0))) {
      setResult(null);
      return;
    }
    let active = true;
    const t = setTimeout(() => {
      planStock(productId, soldN, stockN === undefined ? undefined : Math.floor(stockN)).then(
        (r) => active && setResult(r),
      );
    }, 250);
    return () => {
      active = false;
      clearTimeout(t);
    };
  }, [productId, sold, stock]);

  const byCategory = useMemo(() => {
    const m = new Map<string, StockPlanRow[]>();
    for (const p of [...products].sort((a, b) => a.name.localeCompare(b.name))) {
      m.set(p.category, [...(m.get(p.category) ?? []), p]);
    }
    return [...m.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  }, [products]);

  // Some products share a name (e.g. two colourways); add the style code to tell them apart.
  const label = useMemo(() => {
    const count = new Map<string, number>();
    for (const p of products) count.set(p.name, (count.get(p.name) ?? 0) + 1);
    return (p: StockPlanRow) => {
      if ((count.get(p.name) ?? 0) < 2) return p.name;
      const code = p.productId.match(/([a-z]\d{4}-\d{3})$/i)?.[1];
      return code ? `${p.name} · ${code.toUpperCase()}` : p.name;
    };
  }, [products]);

  const r = result;
  const inputCls =
    'mt-1 w-full border bg-white px-3 py-2 text-sm text-[#1a1714] outline-none hairline focus:border-[#1a1714]';

  return (
    <div className="mt-4 grid gap-0 border bg-white hairline lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div className="border-b p-5 hairline lg:border-b-0 lg:border-r">
        <p className="text-xs font-semibold uppercase tracking-[0.12em] text-stone-500">Try a product</p>
        <label className="mt-3 block text-xs font-medium text-stone-600">
          Product
          <select value={productId} onChange={(e) => setProductId(e.target.value)} className={inputCls}>
            {byCategory.map(([cat, items]) => (
              <optgroup key={cat} label={cat}>
                {items.map((p) => (
                  <option key={p.productId} value={p.productId}>
                    {label(p)}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        <div className="mt-3 grid grid-cols-2 gap-3">
          <label className="block text-xs font-medium text-stone-600">
            Sold last month
            <input
              type="number"
              min={0}
              inputMode="numeric"
              value={sold}
              onChange={(e) => setSold(e.target.value)}
              placeholder={base ? String(base.lastMonthUnits) : ''}
              className={inputCls}
            />
          </label>
          <label className="block text-xs font-medium text-stone-600">
            In stock now
            <input
              type="number"
              min={0}
              inputMode="numeric"
              value={stock}
              onChange={(e) => setStock(e.target.value)}
              placeholder={base ? String(base.onHand) : ''}
              className={inputCls}
            />
          </label>
        </div>
        <p className="mt-2 text-xs text-stone-400">Leave a field empty to use the demo figure shown in grey.</p>
      </div>

      <div className="p-5" aria-live="polite">
        {!r ? (
          <div className="h-40 animate-pulse bg-[#f5f5f5]" />
        ) : (
          <>
            <ol className="space-y-2 text-sm text-stone-600">
              <Step n={1}>
                Sold last month: <B>{compactNum(r.lastMonthUnits)}</B>
                {r.lastMonthSource === 'demo' && <span className="text-stone-400"> (demo figure)</span>}
              </Step>
              <Step n={2}>
                The model forecasts <B>{r.category}</B> sales {r.categoryChange >= 0 ? 'up' : 'down'}{' '}
                <B>{signedPct(r.categoryChange)}</B> next month, so this product should sell about{' '}
                <B>{compactNum(r.predictedUnits)}</B>.
              </Step>
              <Step n={3}>
                The model’s forecasts for {r.category} were off by {(r.categoryErrorWape * 100).toFixed(1)}% on
                average in testing, so add <B>{compactNum(r.safetyUnits)}</B> as a safety buffer.
              </Step>
              <Step n={4}>
                Keep <B>{compactNum(r.recommendedStock)}</B> in stock. You have <B>{compactNum(r.onHand)}</B>.
              </Step>
            </ol>
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t pt-4 hairline">
              <div>
                <p className="text-xs uppercase tracking-wider text-stone-500">Order now</p>
                <p className="display text-4xl text-[#1a1714] tabular-nums">
                  {r.unitsToOrder > 0 ? `+${compactNum(r.unitsToOrder)}` : '0'}
                  <span className="ml-2 text-base text-stone-500">units</span>
                </p>
              </div>
              <div className="text-right">
                <RiskTag risk={r.risk} />
                <p className="mt-1 max-w-[16rem] text-xs text-stone-500">{RISK[r.risk].help}</p>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

function Step({ n, children }: { n: number; children: React.ReactNode }) {
  return (
    <li className="flex gap-3">
      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center border text-[0.65rem] font-semibold text-[#1a1714] hairline">
        {n}
      </span>
      <span>{children}</span>
    </li>
  );
}

function B({ children }: { children: React.ReactNode }) {
  return <span className="font-semibold text-[#1a1714] tabular-nums">{children}</span>;
}
