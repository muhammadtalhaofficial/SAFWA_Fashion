import { useEffect, useMemo, useState } from 'react';
import { getDemandByCategory, type CategoryForecast, type DemandByCategory } from '../api/safwa';
import { compactNum } from '../lib/format';
import { DataSource } from './DataSource';

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

/** Per-category weekly demand forecast trained on the cleaned H&M data
 *  (ml/models/demand_by_category). Shows the backtest against baselines, so the
 *  numbers on screen are tied to the trained artifact. */
export function CategoryForecastPanel() {
  const [d, setD] = useState<DemandByCategory | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    getDemandByCategory().then((r) => {
      if (!active) return;
      setD(r);
      setLoaded(true);
      if (r) {
        const top = Object.entries(r.per_category).sort((a, b) => b[1].units_last_4_weeks - a[1].units_last_4_weeks)[0];
        setSelected(top?.[0] ?? null);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const cats = useMemo(
    () => (d ? Object.entries(d.per_category).sort((a, b) => b[1].units_last_4_weeks - a[1].units_last_4_weeks) : []),
    [d],
  );
  const methods = useMemo(
    // Only the served method and the baselines it has to beat.
    () =>
      d
        ? Object.entries(d.comparison)
            .filter(([name, m]) => name === d.model || m.kind === 'baseline')
            .sort((a, b) => a[1].wape_h1_4 - b[1].wape_h1_4)
        : [],
    [d],
  );

  if (!loaded) return <div className="mt-10 h-64 animate-pulse bg-[#f5f5f5]" />;
  if (!d) {
    return (
      <div className="mt-10 border border-dashed bg-[#f5f5f5] p-5 text-xs leading-relaxed text-stone-500 hairline">
        <p className="text-sm font-semibold text-[#1a1714]">Demand per category · not trained</p>
        Run <span className="font-mono">ml/data_cleaning/hm/step2_clean.py</span>, then{' '}
        <span className="font-mono">ml/models/demand_by_category/train.py</span>.
      </div>
    );
  }

  const served = d.comparison[d.model];
  const best = d.comparison[d.best_baseline];
  const bestH1 = Math.min(...Object.values(d.comparison).filter((m) => m.kind === 'baseline').map((m) => m.wape_h1));
  const sel = selected ? d.per_category[selected] : null;

  return (
    <section className="mt-10">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">Demand per category</h2>
          <p className="mt-1 text-xs text-stone-500">
            {d.categories} categories · {d.weeks} weeks of cleaned H&amp;M sales ({d.first_week} to {d.last_week}) ·
            tested on {d.test_weeks[0]} to {d.test_weeks[1]}, weeks the model never saw
          </p>
        </div>
        <span className="border px-2 py-0.5 text-[0.62rem] font-medium uppercase tracking-wide text-[#1a1714] hairline">
          Served: {d.model}
        </span>
      </div>
      <DataSource className="mt-4" data="hm" method={{ model: 'Gradient Boosting + seasonal naive (average)' }} />

      <div className="mt-4 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="Error next week" value={pct(served.wape_h1)} note={`best baseline ${pct(bestH1)}`} />
        <Stat label="Error 1 to 4 weeks" value={pct(served.wape_h1_4)} note={`best baseline ${pct(best.wape_h1_4)}`} />
        <Stat
          label="Next-week gain vs baseline"
          value={pct(Math.abs(d.improvement_vs_best_baseline_h1))}
          note={d.improvement_vs_best_baseline_h1 >= 0 ? 'lower error' : 'higher error'}
        />
        <Stat label="Bias 1 to 4 weeks" value={`${served.bias_h1_4 >= 0 ? '+' : ''}${pct(served.bias_h1_4)}`} note="+ means over-forecast" />
      </div>

      <div className="mt-5 grid gap-5 lg:grid-cols-[1.25fr_1fr]">
        {/* Category table */}
        <div className="overflow-x-auto border bg-white hairline">
          <table className="w-full min-w-[560px] text-sm">
            <thead>
              <tr className="border-b bg-[#f5f5f5] text-left text-xs uppercase tracking-wider text-stone-500 hairline">
                <th className="px-4 py-3 font-medium">Category</th>
                <th className="px-4 py-3 text-right font-medium">Last 4 wks</th>
                <th className="px-4 py-3 text-right font-medium">Next 4 wks</th>
                <th className="px-4 py-3 text-right font-medium">Change</th>
                <th className="px-4 py-3 text-right font-medium">Test error</th>
              </tr>
            </thead>
            <tbody>
              {cats.map(([name, c]) => (
                <tr
                  key={name}
                  onClick={() => setSelected(name)}
                  className={`cursor-pointer border-b last:border-b-0 hairline ${
                    selected === name ? 'bg-[#f1f1f1]' : 'hover:bg-[#fafafa]'
                  }`}
                >
                  <td className="px-4 py-2.5">
                    <button type="button" className="text-left font-medium text-[#1a1714]" onClick={() => setSelected(name)}>
                      {name}
                    </button>
                    {!c.in_store && <span className="ml-2 text-[0.65rem] uppercase tracking-wide text-stone-400">not in store range</span>}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">{compactNum(c.units_last_4_weeks)}</td>
                  <td className="px-4 py-2.5 text-right font-medium tabular-nums">{compactNum(c.forecast_next_4_weeks)}</td>
                  <td className="px-4 py-2.5 text-right tabular-nums text-stone-600">
                    {c.change_vs_last_4_weeks == null ? '—' : `${c.change_vs_last_4_weeks >= 0 ? '+' : ''}${pct(c.change_vs_last_4_weeks)}`}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums text-stone-600">{pct(c.test_wape_model)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Selected category chart */}
        <div className="border bg-white p-5 hairline">
          {sel && selected && (
            <>
              <p className="text-sm font-semibold text-[#1a1714]">{selected}</p>
              <p className="mt-0.5 text-xs text-stone-500">
                Weekly units: last 26 weeks, then the {d.horizon_weeks}-week forecast with an 80% range
              </p>
              <CategoryChart c={sel} />
              <p className="mt-2 text-[0.68rem] text-stone-500">
                Same 4 weeks last year: {compactNum(sel.same_4_weeks_last_year)} units. Test error {pct(sel.test_wape_model)} vs{' '}
                {pct(sel.test_wape_best_baseline)} for the best baseline.
              </p>
            </>
          )}
        </div>
      </div>

      {/* Method comparison */}
      <div className="mt-5 overflow-x-auto border bg-white hairline">
        <table className="w-full min-w-[640px] text-sm">
          <thead>
            <tr className="border-b bg-[#f5f5f5] text-left text-xs uppercase tracking-wider text-stone-500 hairline">
              <th className="px-4 py-3 font-medium">Method (same test weeks)</th>
              <th className="px-4 py-3 font-medium">Type</th>
              <th className="px-4 py-3 text-right font-medium">Error next week</th>
              <th className="px-4 py-3 text-right font-medium">Error 1 to 4 weeks</th>
              <th className="px-4 py-3 text-right font-medium">Tuning error</th>
            </tr>
          </thead>
          <tbody>
            {methods.map(([name, m]) => (
              <tr key={name} className={`border-b last:border-b-0 hairline ${name === d.model ? 'font-semibold' : ''}`}>
                <td className="px-4 py-2.5 text-[#1a1714]">
                  {name}
                  {name === d.model && <span className="ml-2 text-[0.65rem] uppercase tracking-wide text-stone-500">served</span>}
                </td>
                <td className="px-4 py-2.5 text-stone-600">{m.kind}</td>
                <td className="px-4 py-2.5 text-right tabular-nums">{pct(m.wape_h1)}</td>
                <td className="px-4 py-2.5 text-right tabular-nums">{pct(m.wape_h1_4)}</td>
                <td className="px-4 py-2.5 text-right tabular-nums text-stone-500">{pct(m.tune_wape_h1_4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-[0.68rem] leading-relaxed text-stone-500">
        Error is WAPE: total absolute error divided by total units sold, lower is better. The served method is the
        one with the lowest error on the earlier tuning weeks, so the test numbers are not chosen in hindsight.
        Full report: ml/models/demand_by_category/reports/DEMAND_BY_CATEGORY.md
      </p>
    </section>
  );
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="border bg-white p-4 hairline">
      <p className="eyebrow text-stone-500">{label}</p>
      <p className="display mt-2 text-3xl text-[#1a1714]">{value}</p>
      <p className="mt-1 text-[0.68rem] text-stone-500">{note}</p>
    </div>
  );
}

function CategoryChart({ c }: { c: CategoryForecast }) {
  const W = 460;
  const H = 200;
  const P = { l: 44, r: 10, t: 12, b: 24 };
  const hist = c.history.map((h) => h.units);
  const fc = c.forecast;
  const n = hist.length + fc.length;
  const vmax = Math.max(...hist, ...fc.map((f) => f.upper)) * 1.05 || 1;
  const x = (i: number) => P.l + (i * (W - P.l - P.r)) / (n - 1);
  const y = (v: number) => P.t + (1 - v / vmax) * (H - P.t - P.b);
  const histPts = hist.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
  const off = hist.length;
  const fcPts = [`${x(off - 1).toFixed(1)},${y(hist[hist.length - 1]).toFixed(1)}`]
    .concat(fc.map((f, i) => `${x(off + i).toFixed(1)},${y(f.units).toFixed(1)}`))
    .join(' ');
  const band =
    fc.map((f, i) => `${x(off + i).toFixed(1)},${y(f.upper).toFixed(1)}`).join(' ') +
    ' ' +
    fc
      .map((f, i) => `${x(off + i).toFixed(1)},${y(f.lower).toFixed(1)}`)
      .reverse()
      .join(' ');
  const ticks = [0, 0.5, 1].map((k) => k * vmax);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 w-full" role="img" aria-label="Category demand history and forecast">
      {ticks.map((v) => (
        <g key={v}>
          <line x1={P.l} x2={W - P.r} y1={y(v)} y2={y(v)} stroke="#e5e5e5" />
          <text x={P.l - 6} y={y(v) + 4} fontSize="10" textAnchor="end" fill="#737373">
            {compactNum(Math.round(v))}
          </text>
        </g>
      ))}
      <polygon points={band} fill="#e5e5e5" stroke="#a3a3a3" strokeWidth="0.75" />
      <polyline points={histPts} fill="none" stroke="#1a1714" strokeWidth="2" />
      <polyline points={fcPts} fill="none" stroke="#1a1714" strokeWidth="2" strokeDasharray="5 4" />
      <line x1={x(off - 1)} x2={x(off - 1)} y1={P.t} y2={H - P.b} stroke="#a3a3a3" strokeDasharray="2 3" />
      <text x={P.l} y={H - 6} fontSize="10" fill="#737373">{c.history[0].week_start}</text>
      <text x={x(off - 1)} y={H - 6} fontSize="10" textAnchor="middle" fill="#737373">today</text>
      <text x={W - P.r} y={H - 6} fontSize="10" textAnchor="end" fill="#737373">{fc[fc.length - 1].week_start}</text>
    </svg>
  );
}
