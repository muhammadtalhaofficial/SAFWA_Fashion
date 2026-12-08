import { useEffect, useState } from 'react';
import { ArrowRight, LineChart } from 'lucide-react';
import {
  forecast,
  getModelComparison,
  predictFuture,
  type AlertAction,
  type ForecastResult,
  type FutureForecast,
  type ModelComparison,
} from '../api/safwa';
import { compactNum, compactMoney } from '../lib/format';
import { ProductMedia } from '../components/ProductMedia';
import { Link } from '../lib/router';
import { DataSource } from './DataSource';

const ACTION_STYLE: Record<AlertAction, { text: string; bg: string; fg: string }> = {
  Reorder: { text: 'Reorder', bg: '#f1f1f1', fg: '#1a1714' },
  Markdown: { text: 'Markdown', bg: '#e5e5e5', fg: '#1a1714' },
  Hold: { text: 'Hold', bg: '#f5f5f5', fg: '#737373' },
};

export function AdminOverview() {
  const [data, setData] = useState<ForecastResult | null>(null);
  const [future, setFuture] = useState<FutureForecast | null>(null);
  const [models, setModels] = useState<ModelComparison | null>(null);

  useEffect(() => {
    let active = true;
    forecast().then((r) => active && setData(r));
    predictFuture(6).then((r) => active && setFuture(r));
    getModelComparison().then((r) => active && setModels(r));
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="rise mx-auto max-w-[1200px]">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">Dashboard</h1>
          <p className="mt-1 max-w-xl text-sm text-stone-500">
            A one-page summary: how the store’s products are selling, what the demand model expects next, and how
            well the size-fit model works. Each block says which data it uses and which model, if any.
          </p>
        </div>
        {data && (
          <div className="flex gap-8 sm:gap-10">
            <Stat label="Total Sales" value={compactMoney(data.totalSalesUsd)} />
            <Stat label="Total Units" value={compactNum(data.totalUnits)} />
            <Stat label="Est. Cost" value={compactMoney(data.totalCostUsd)} />
          </div>
        )}
      </div>

      <DataSource
        className="mt-4"
        data="store"
        method={{ rule: 'sales = units sold × price; cost estimated at 38% of sales' }}
      />

      {/* Forward-looking forecast strip */}
      <Link
        to="/admin/forecast"
        className="group mt-6 flex flex-wrap items-center justify-between gap-4 border border-[#1a1714]/40 bg-[#f1f1f1]/50 px-5 py-4 transition-colors hover:border-[#1a1714] sm:px-6"
      >
        <div className="flex items-center gap-4">
          <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#1a1714] text-[#ffffff]">
            <LineChart className="h-4 w-4" />
          </span>
          <div>
            <p className="eyebrow text-[#1a1714]">
              Projected demand · next {future ? future.horizonWeeks : 6} weeks
            </p>
            <p className="mt-0.5 flex items-baseline gap-2">
              <span className="display text-2xl text-[#1a1714] sm:text-3xl">
                {future ? `${compactNum(future.projectedUnits)}` : '—'}
              </span>
              {future && (
                <span className="text-xs text-stone-500 tabular-nums">
                  {future.seriesUnits} · {Math.round(future.confidence * 100)}% confidence
                </span>
              )}
            </p>
          </div>
        </div>
        <span className="flex items-center gap-1.5 text-sm font-medium text-[#1a1714]">
          See full forecast
          <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-1" />
        </span>
      </Link>

      <DataSource className="mt-2" data="hm" method={{ model: 'Linear Regression (trend + yearly season)' }} />

      {/* Chart */}
      <div className="mt-6 overflow-hidden rounded-sm bg-[#1d1b18] p-6 text-[#ffffff] sm:p-8">
        <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-col gap-0.5 text-xs">
            <span className="border-b border-[#ffffff] pb-1 font-medium">
              Trained demand model — weekly units
            </span>
            {data?.seriesLabel && <span className="pt-1 text-[0.68rem] text-stone-400">{data.seriesLabel}</span>}
          </div>
          <div className="flex flex-wrap items-center gap-4 text-[0.7rem] text-stone-300">
            <Legend color="rgba(255,255,255,0.45)" label="Actual" area />
            <Legend color="#ffffff" label="Model (fitted)" />
          </div>
        </div>
        {data ? <ForecastChart series={data.series} /> : <div className="h-64 animate-pulse rounded bg-white/5" />}
        <DataSource
          dark
          className="mt-5"
          data="hm"
          method={{ model: 'Linear Regression' }}
          note="Last 12 weeks: what H&M actually sold (shaded) against what the model fitted (line)."
        />
      </div>

      {/* Alerts */}
      <div className="mt-10 flex items-center justify-between">
        <h2 className="text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">
          Alerts {data ? `(${data.signals.length})` : ''}
        </h2>
        <Link to="/admin/inventory" className="text-xs font-medium text-stone-500 hover:text-[#1a1714]">
          View all inventory
        </Link>
      </div>
      <DataSource className="mt-3" data="store" method={{ rule: SELL_RULE }} />
      <div className="mt-5 grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5">
        {data?.signals.map((s) => {
          const style = ACTION_STYLE[s.action];
          return (
            <div key={s.product.id} className="border bg-white p-3 hairline">
              <div className="aspect-square overflow-hidden bg-[#e5e5e5]">
                <ProductMedia product={s.product} />
              </div>
              <div className="mt-3 flex items-center justify-between">
                <span className="text-xs font-medium text-stone-500 tabular-nums">
                  {Math.round(s.sellThrough * 100)}% sold
                </span>
                <Sparkbars value={s.sellThrough} />
              </div>
              <p className="mt-1 truncate text-sm font-medium text-[#1a1714]">{s.product.name}</p>
              <div className="mt-2 flex items-center justify-between">
                <span
                  className="px-2 py-0.5 text-[0.68rem] font-semibold"
                  style={{ backgroundColor: style.bg, color: style.fg }}
                >
                  {style.text}
                </span>
                <span className="text-[0.68rem] text-stone-400 tabular-nums">
                  ~{compactNum(s.nextMonthUnits)}/mo
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {models && <ModelComparisonCard data={models} />}

    </div>
  );
}

const SELL_RULE = 'sell-through = sold ÷ (sold + in stock); 80% or more → Reorder, 40% or less → Markdown, otherwise Hold';

const METRIC_ROWS: { key: 'accuracy' | 'balanced_accuracy' | 'macro_f1' | 'roc_auc'; label: string }[] = [
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'balanced_accuracy', label: 'Balanced accuracy' },
  { key: 'macro_f1', label: 'Macro-F1' },
  { key: 'roc_auc', label: 'ROC-AUC' },
];

type ColKey =
  | 'baseline'
  | 'linear_regression'
  | 'logistic_regression'
  | 'gradient_descent'
  | 'svm'
  | 'knn'
  | 'decision_tree'
  | 'random_forest'
  | 'gradient_boosting';

const ALL_COLS: { key: ColKey; label: string }[] = [
  { key: 'baseline', label: 'Baseline' },
  { key: 'linear_regression', label: 'Linear Reg.' },
  { key: 'logistic_regression', label: 'Logistic Reg.' },
  { key: 'gradient_descent', label: 'Gradient Descent' },
  { key: 'svm', label: 'SVM' },
  { key: 'knn', label: 'KNN' },
  { key: 'decision_tree', label: 'Decision Tree' },
  { key: 'random_forest', label: 'Random Forest' },
  { key: 'gradient_boosting', label: 'Gradient Boosting' },
];

function ModelComparisonCard({ data }: { data: ModelComparison }) {
  const active = data.active_model ?? 'gradient_boosting';
  const activeLabel = ALL_COLS.find((c) => c.key === active)?.label ?? 'the top model';
  // Only the model the store actually serves, next to the baseline it has to beat.
  const cols = ALL_COLS.filter((c) => c.key === 'baseline' || (c.key === active && Boolean(data[c.key])));
  const best = (row: (typeof METRIC_ROWS)[number]['key']) =>
    Math.max(...cols.map((c) => data[c.key]?.[row] ?? -Infinity));
  const servedKey = cols.find((c) => c.key !== 'baseline')?.key;
  const servedF1 = servedKey ? data[servedKey]?.macro_f1 : undefined;

  return (
    <div className="mt-10">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <h2 className="text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">
          Fit model performance
        </h2>
        <span className="text-xs text-stone-500">
          RentTheRunway · {data.test_rows.toLocaleString()} test rentals
        </span>
      </div>

      <DataSource
        className="mt-3"
        data="rtr"
        method={{ model: 'Gradient Boosting' }}
        note="The model behind the store’s Size Finder: predicts whether a size will run small, fit or run large."
      />
      <div className="mt-4 overflow-x-auto border bg-white hairline">
        <table className="w-full min-w-[480px] text-sm">
          <thead>
            <tr className="border-b bg-[#f5f5f5] text-left text-xs uppercase tracking-wider text-stone-500 hairline">
              <th className="px-4 py-3 font-medium">Metric</th>
              {cols.map((c) => (
                <th key={c.key} className="px-4 py-3 text-right font-medium">
                  <span className="inline-flex items-center gap-1.5">
                    {c.label}
                    {c.key === active && (
                      <span className="rounded-sm bg-[#f1f1f1] px-1.5 py-0.5 text-[0.6rem] font-semibold text-[#1a1714]">
                        SERVED
                      </span>
                    )}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {METRIC_ROWS.map((row) => (
              <tr key={row.key} className="border-b last:border-b-0 hairline">
                <td className="px-4 py-3 text-stone-600">{row.label}</td>
                {cols.map((c) => {
                  const val = data[c.key]?.[row.key];
                  const isWin = typeof val === 'number' && val === best(row.key);
                  return (
                    <td key={c.key} className="px-4 py-3 text-right tabular-nums">
                      <span className={isWin ? 'font-semibold text-[#1a1714]' : 'text-[#1a1714]'}>
                        {typeof val === 'number' ? val.toFixed(3) : '—'}
                      </span>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-stone-400">
        {activeLabel} is the model behind the Size Finder: trained from scratch (NumPy) on the RentTheRunway
        clothing-fit data, with balanced training weights and validation-tuned per-class decision thresholds.
        Scores are on the held-out test set{data.source ? ` (${data.source})` : ''}. The baseline always
        predicts “fits”, so it wins raw accuracy while never catching a misfit; macro-F1 rewards catching
        misfits, and there the model scores {servedF1?.toFixed(2) ?? '—'} against the
        baseline’s {data.baseline.macro_f1.toFixed(2)}.
      </p>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <p className="eyebrow text-stone-400">{label}</p>
      <p className="display mt-1 text-3xl text-[#1a1714]">{value}</p>
    </div>
  );
}

function Legend({ color, label, dash, area }: { color: string; label: string; dash?: boolean; area?: boolean }) {
  return (
    <span className="flex items-center gap-1.5">
      <span
        className="inline-block h-2.5 w-2.5 rounded-full"
        style={{
          backgroundColor: area ? color : 'transparent',
          border: area ? 'none' : `2px ${dash ? 'dashed' : 'solid'} ${color}`,
        }}
      />
      {label}
    </span>
  );
}

function ForecastChart({ series }: { series: ForecastResult['series'] }) {
  const W = 1000;
  const H = 300;
  const padX = 40;
  const padY = 24;
  const n = series.length;

  // Dynamic y-scale: the trained model's weekly units are far larger than the
  // old 0..100 index, so derive the ceiling from the data.
  const maxRaw = Math.max(1, ...series.flatMap((s) => [s.actual, s.model]));
  const step = Math.pow(10, Math.floor(Math.log10(maxRaw)) - 1) || 1;
  const maxY = Math.ceil((maxRaw * 1.1) / step) * step;

  const x = (i: number) => padX + (i / Math.max(1, n - 1)) * (W - padX * 2);
  const y = (v: number) => padY + (1 - v / maxY) * (H - padY * 2);

  const actualArea =
    `M ${x(0)} ${H - padY} ` +
    series.map((s, i) => `L ${x(i)} ${y(s.actual)}`).join(' ') +
    ` L ${x(n - 1)} ${H - padY} Z`;
  const modelLine = series.map((s, i) => `${i === 0 ? 'M' : 'L'} ${x(i)} ${y(s.model)}`).join(' ');

  const gridVals = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(maxY * f));
  const compact = (v: number) => (v >= 1000 ? `${Math.round(v / 1000)}k` : `${v}`);

  return (
    <div className="w-full">
      <svg viewBox={`0 0 ${W} ${H + 24}`} className="w-full" role="img" aria-label="Trained demand model: actual vs fitted weekly units">
        {gridVals.map((g) => (
          <g key={g}>
            <line x1={padX} x2={W - padX} y1={y(g)} y2={y(g)} stroke="rgba(255,255,255,0.07)" strokeWidth="1" />
            <text x={0} y={y(g) + 4} fontSize="11" fill="rgba(244,241,234,0.4)">{compact(g)}</text>
          </g>
        ))}
        <path d={actualArea} fill="rgba(255,255,255,0.10)" stroke="rgba(255,255,255,0.45)" strokeWidth="1.5" strokeLinejoin="round" />
        <path d={modelLine} fill="none" stroke="#ffffff" strokeWidth="2.5" strokeLinejoin="round" />
        {series.map((s, i) => (
          <circle key={i} cx={x(i)} cy={y(s.model)} r="3.5" fill="#ffffff" stroke="#1d1b18" strokeWidth="1.5" />
        ))}
        {series.map((s, i) => (
          <text key={s.month} x={x(i)} y={H - 2} textAnchor="middle" fontSize="11" fill="rgba(244,241,234,0.6)">
            {s.month}
          </text>
        ))}
      </svg>
    </div>
  );
}

function Sparkbars({ value }: { value: number }) {
  const bars = [0.4, 0.7, 0.55, 0.9, 0.65];
  const accent = value >= 0.8 ? '#1a1714' : value <= 0.4 ? '#a3a3a3' : '#737373';
  return (
    <span className="flex items-end gap-0.5" aria-hidden>
      {bars.map((b, i) => (
        <span key={i} className="w-0.5 rounded-sm" style={{ height: `${6 + b * 10}px`, backgroundColor: accent }} />
      ))}
    </span>
  );
}
