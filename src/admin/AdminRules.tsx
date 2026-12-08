import { useMemo, useState } from 'react';
import { Check, RotateCcw, TrendingDown, TrendingUp } from 'lucide-react';
import { PRODUCTS } from '../data/products';
import { RULES, sellThrough } from '../data/rules';
import { DataSource } from './DataSource';

export function AdminRules() {
  const [reorderAt, setReorderAt] = useState(Math.round(RULES.reorderAt * 100));
  const [markdownAt, setMarkdownAt] = useState(Math.round(RULES.markdownAt * 100));
  const [saved, setSaved] = useState(false);

  // Keep the two thresholds from crossing.
  const safeMarkdown = Math.min(markdownAt, reorderAt - 5);
  const safeReorder = Math.max(reorderAt, markdownAt + 5);

  const buckets = useMemo(() => {
    const c = { Reorder: 0, Hold: 0, Markdown: 0 };
    PRODUCTS.forEach((p) => {
      const st = sellThrough(p) * 100;
      if (st >= safeReorder) c.Reorder += 1;
      else if (st <= safeMarkdown) c.Markdown += 1;
      else c.Hold += 1;
    });
    return c;
  }, [safeReorder, safeMarkdown]);

  const dirty =
    safeReorder !== Math.round(RULES.reorderAt * 100) ||
    safeMarkdown !== Math.round(RULES.markdownAt * 100);

  return (
    <div className="rise mx-auto max-w-[820px]">
      <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">Inventory Rules</h1>
      <p className="mt-1 text-sm text-stone-500">
        The two thresholds that turn a product’s sell-through into an action: Reorder, Markdown or Hold.
      </p>
      <DataSource className="mt-4" data="store" method={{ rule: 'sell-through = sold ÷ (sold + in stock); 80% or more → Reorder, 40% or less → Markdown, otherwise Hold' }} />

      {/* Reorder rule */}
      <RuleCard
        icon={<TrendingUp className="h-5 w-5 text-[#1a1714]" />}
        title="Reorder"
        tint="#f1f1f1"
        fg="#1a1714"
        description="Strong demand with limited stock. Flag the style to reorder before it sells out."
        valueLabel={`Sell-through ≥ ${safeReorder}%`}
      >
        <Slider value={safeReorder} min={55} max={95} onChange={setReorderAt} color="#1a1714" />
      </RuleCard>

      {/* Markdown rule */}
      <RuleCard
        icon={<TrendingDown className="h-5 w-5 text-[#1a1714]" />}
        title="Markdown"
        tint="#e5e5e5"
        fg="#1a1714"
        description="Slow mover or overstock. Flag the style for a markdown to clear inventory."
        valueLabel={`Sell-through ≤ ${safeMarkdown}%`}
      >
        <Slider value={safeMarkdown} min={10} max={50} onChange={setMarkdownAt} color="#1a1714" />
      </RuleCard>

      {/* Hold (derived) */}
      <div className="mt-4 flex items-center gap-3 border bg-[#f5f5f5] px-5 py-4 hairline">
        <span className="flex h-9 w-9 items-center justify-center rounded-full bg-white text-stone-500">
          =
        </span>
        <div>
          <p className="text-sm font-semibold text-[#1a1714]">Hold</p>
          <p className="text-xs text-stone-500">
            Everything in between — sell-through {safeMarkdown}–{safeReorder}%. No action needed.
          </p>
        </div>
      </div>

      {/* Live preview */}
      <div className="mt-8">
        <p className="eyebrow text-stone-500">Live preview · {PRODUCTS.length} styles</p>
        <div className="mt-3 grid grid-cols-3 gap-3">
          <PreviewTile label="Reorder" count={buckets.Reorder} bg="#f1f1f1" fg="#1a1714" />
          <PreviewTile label="Hold" count={buckets.Hold} bg="#f5f5f5" fg="#737373" />
          <PreviewTile label="Markdown" count={buckets.Markdown} bg="#e5e5e5" fg="#1a1714" />
        </div>
      </div>

      <div className="mt-8 flex items-center gap-3">
        <button
          type="button"
          disabled={!dirty}
          onClick={() => {
            setSaved(true);
            setTimeout(() => setSaved(false), 2200);
          }}
          className="flex items-center gap-2 bg-[#1a1714] px-6 py-3 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:opacity-40"
        >
          {saved ? <><Check className="h-4 w-4" /> Saved</> : 'Save rules'}
        </button>
        <button
          type="button"
          onClick={() => {
            setReorderAt(Math.round(RULES.reorderAt * 100));
            setMarkdownAt(Math.round(RULES.markdownAt * 100));
          }}
          className="flex items-center gap-2 border px-4 py-3 text-sm text-stone-500 transition-colors hover:text-[#1a1714] hairline"
        >
          <RotateCcw className="h-4 w-4" /> Reset
        </button>
      </div>

      <p className="mt-5 text-xs text-stone-400">
        These rules run on top of the demand model. When the FastAPI backend is connected, saving
        will persist the thresholds server-side so the storefront and forecasts share one source of
        truth.
      </p>
    </div>
  );
}

function RuleCard({
  icon,
  title,
  tint,
  fg,
  description,
  valueLabel,
  children,
}: {
  icon: React.ReactNode;
  title: string;
  tint: string;
  fg: string;
  description: string;
  valueLabel: string;
  children: React.ReactNode;
}) {
  return (
    <div className="mt-4 border bg-white p-5 hairline">
      <div className="flex items-start justify-between gap-4">
        <div className="flex items-start gap-3">
          <span
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full"
            style={{ backgroundColor: tint }}
          >
            {icon}
          </span>
          <div>
            <p className="text-sm font-semibold text-[#1a1714]">{title}</p>
            <p className="mt-0.5 max-w-sm text-xs text-stone-500">{description}</p>
          </div>
        </div>
        <span
          className="shrink-0 whitespace-nowrap px-2.5 py-1 text-xs font-semibold tabular-nums"
          style={{ backgroundColor: tint, color: fg }}
        >
          {valueLabel}
        </span>
      </div>
      <div className="mt-4 pl-12">{children}</div>
    </div>
  );
}

function Slider({
  value,
  min,
  max,
  onChange,
  color,
}: {
  value: number;
  min: number;
  max: number;
  onChange: (v: number) => void;
  color: string;
}) {
  return (
    <div className="flex items-center gap-3">
      <span className="w-8 text-xs text-stone-400 tabular-nums">{min}%</span>
      <input
        type="range"
        min={min}
        max={max}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-1 flex-1 cursor-pointer appearance-none rounded-full bg-[#e5e5e5]"
        style={{ accentColor: color }}
      />
      <span className="w-8 text-right text-xs text-stone-400 tabular-nums">{max}%</span>
    </div>
  );
}

function PreviewTile({ label, count, bg, fg }: { label: string; count: number; bg: string; fg: string }) {
  return (
    <div className="rounded-sm border p-4 text-center hairline" style={{ backgroundColor: bg }}>
      <p className="display text-3xl" style={{ color: fg }}>
        {count}
      </p>
      <p className="mt-1 text-xs font-medium" style={{ color: fg }}>
        {label}
      </p>
    </div>
  );
}
