import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { BrainCircuit, ChevronLeft, RotateCcw, Ruler, X } from 'lucide-react';
import type { Product, Size } from '../data/products';
import {
  measureKeys,
  predictFit,
  recommendSize,
  type FitPrediction,
  type FitStatus,
  type Measurements,
  type SizeRecommendation,
} from '../api/safwa';

const MEASURE_KEY = 'safwa.measurements.v1';
const PROFILE_KEY = 'safwa.fitprofile.v1';

const ALPHA_TO_NUMERIC: Record<string, number> = { XS: 2, S: 6, M: 10, L: 14, XL: 18, XXL: 22 };

/** Our size label as the numeric size scale the fit model was trained on. */
function toModelSize(size: string): number {
  if (ALPHA_TO_NUMERIC[size] !== undefined) return ALPHA_TO_NUMERIC[size];
  const waist = Number(size);
  if (Number.isFinite(waist) && waist >= 24) return Math.max(0, (waist - 26) * 2); // jeans waist in inches
  return 10;
}

/** Our category as the garment category the fit model knows. */
function toModelCategory(product: Product): string {
  const keys = measureKeys(product);
  switch (product.category) {
    case 'Outerwear':
      return 'jacket';
    case 'Dresses':
      return 'dress';
    case 'Skirts':
      return 'skirt';
    case 'Shorts':
      return 'shorts';
    case 'Sweaters':
      return 'sweater';
    default:
      return keys.includes('hips') && !keys.includes('chest') ? 'pants' : 'top';
  }
}
const BODY_TYPES = ['hourglass', 'athletic', 'pear', 'petite', 'straight & narrow', 'full bust', 'apple'];

interface FitProfile {
  heightCm: number;
  weightKg: number;
  bodyType: string;
}

function loadProfile(): FitProfile {
  try {
    const raw = localStorage.getItem(PROFILE_KEY);
    if (raw) return JSON.parse(raw) as FitProfile;
  } catch {
    /* ignore */
  }
  return { heightCm: 170, weightKg: 68, bodyType: 'hourglass' };
}

const STATUS_META: Record<FitStatus, { label: string; color: string; soft: string }> = {
  perfect: { label: 'perfect fit', color: '#1a1714', soft: '#f1f1f1' },
  tight: { label: 'snug', color: '#737373', soft: '#f1f1f1' },
  loose: { label: 'relaxed', color: '#525252', soft: '#f5f5f5' },
};

function loadMeasurements(): Measurements {
  try {
    const raw = localStorage.getItem(MEASURE_KEY);
    if (raw) return JSON.parse(raw) as Measurements;
  } catch {
    /* ignore */
  }
  return { chest: 100, waist: 84, hips: 100 };
}

export function SizeAdvisorModal({
  product,
  open,
  onClose,
  onApplySize,
  inStock,
}: {
  product: Product;
  open: boolean;
  onClose: () => void;
  onApplySize?: (size: Size) => void;
  /** Sizes in stock for the selected colour. */
  inStock?: string[];
}) {
  const [step, setStep] = useState<'input' | 'result'>('input');
  const [measurements, setMeasurements] = useState<Measurements>(loadMeasurements);
  const [profile, setProfile] = useState<FitProfile>(loadProfile);
  const [result, setResult] = useState<SizeRecommendation | null>(null);
  const [fitPred, setFitPred] = useState<FitPrediction | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (open) {
      setStep('input');
      setResult(null);
      setFitPred(null);
    }
  }, [open, product.id]);

  const dialogRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    if (open) window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  // Focus management: move focus into the dialog, trap Tab, restore on close.
  useEffect(() => {
    if (!open) return;
    const prev = document.activeElement as HTMLElement | null;
    const node = dialogRef.current;
    const focusables = () =>
      node
        ? Array.from(
            node.querySelectorAll<HTMLElement>(
              'a[href],button:not([disabled]),input:not([disabled]),select,textarea,[tabindex]:not([tabindex="-1"])',
            ),
          ).filter((el) => el.offsetParent !== null)
        : [];
    (focusables()[0] ?? node)?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Tab') return;
      const f = focusables();
      if (f.length === 0) return;
      const first = f[0];
      const last = f[f.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    node?.addEventListener('keydown', onKey);
    return () => {
      node?.removeEventListener('keydown', onKey);
      prev?.focus?.();
    };
  }, [open, step]);

  if (!open) return null;

  const compute = async () => {
    setLoading(true);
    try {
      localStorage.setItem(MEASURE_KEY, JSON.stringify(measurements));
      localStorage.setItem(PROFILE_KEY, JSON.stringify(profile));
    } catch {
      /* ignore */
    }
    const rec = await recommendSize(product.id, measurements, inStock);
    setResult(rec);
    setStep('result');
    setLoading(false);

    // Trained fit classifier: P(small/fit/large) for the recommended size.
    const pred = await predictFit({
      height_in: Math.round(profile.heightCm / 2.54),
      weight_lbs: Math.round(profile.weightKg * 2.2046),
      body_type: profile.bodyType,
      category: toModelCategory(product),
      size: toModelSize(rec.recommendedSize),
    });
    setFitPred(pred);
  };

  return createPortal(
    <div className="fixed inset-0 z-[60] flex items-center justify-center overflow-y-auto p-0 sm:p-6">
      <div className="absolute inset-0 bg-[#1a1714]/50" onClick={onClose} aria-hidden />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label="AI Size Advisor"
        tabIndex={-1}
        className="relative z-10 flex h-full w-full max-w-5xl flex-col overflow-hidden bg-[#ffffff] shadow-2xl outline-none sm:h-auto sm:max-h-[90vh] sm:rounded-sm"
      >
        <button
          type="button"
          aria-label="Close size advisor"
          onClick={onClose}
          className="absolute right-4 top-4 z-20 text-stone-500 hover:text-[#1a1714]"
        >
          <X className="h-5 w-5" />
        </button>

        {step === 'input' ? (
          <InputStep
            product={product}
            measurements={measurements}
            setMeasurements={setMeasurements}
            profile={profile}
            setProfile={setProfile}
            onSubmit={compute}
            loading={loading}
          />
        ) : (
          result && (
            <ResultStep
              product={product}
              result={result}
              fitPred={fitPred}
              inStock={inStock}
              onEdit={() => setStep('input')}
              onRecompute={compute}
              onApply={(size) => {
                onApplySize?.(size);
                onClose();
              }}
            />
          )
        )}
      </div>
    </div>,
    document.body,
  );
}

/* --------------------------- Input step --------------------------- */

function InputStep({
  product,
  measurements,
  setMeasurements,
  profile,
  setProfile,
  onSubmit,
  loading,
}: {
  product: Product;
  measurements: Measurements;
  setMeasurements: (m: Measurements) => void;
  profile: FitProfile;
  setProfile: (p: FitProfile) => void;
  onSubmit: () => void;
  loading: boolean;
}) {
  const keys = measureKeys(product);
  const fields = (
    [
      { key: 'chest', label: 'Chest', hint: 'Around the fullest part' },
      { key: 'waist', label: 'Waist', hint: 'Around the natural waist' },
      { key: 'hips', label: 'Hips', hint: 'Around the fullest part' },
    ] as { key: keyof Measurements; label: string; hint: string }[]
  ).filter((f) => keys.includes(f.key));

  return (
    <div className="overflow-y-auto px-6 py-10 sm:px-12 sm:py-12">
      <div className="mx-auto max-w-lg">
        <div className="flex items-center gap-2 text-[#1a1714]">
          <Ruler className="h-4 w-4" />
          <span className="eyebrow">AI Size Advisor</span>
        </div>
        <h2 className="display mt-3 text-3xl text-[#1a1714]">Find your perfect fit</h2>
        <p className="mt-2 text-sm text-stone-500">
          Enter your measurements for <span className="font-medium text-[#1a1714]">{product.name}</span>.
          We compare them to the garment size chart and recommend the closest size.
        </p>

        <div className="mt-8 space-y-5">
          {fields.map((f) => (
            <div key={f.key}>
              <div className="flex items-baseline justify-between">
                <label htmlFor={f.key} className="text-sm font-medium text-[#1a1714]">
                  {f.label}
                </label>
                <span className="text-xs text-stone-400">{f.hint}</span>
              </div>
              <div className="mt-2 flex items-center gap-3">
                <input
                  id={f.key}
                  type="range"
                  min={60}
                  max={140}
                  value={measurements[f.key]}
                  onChange={(e) =>
                    setMeasurements({ ...measurements, [f.key]: Number(e.target.value) })
                  }
                  className="h-1 flex-1 cursor-pointer appearance-none rounded-full bg-[#d4d4d4] accent-[#1a1714]"
                />
                <div className="flex items-center gap-1">
                  <input
                    type="number"
                    min={60}
                    max={140}
                    value={measurements[f.key]}
                    onChange={(e) =>
                      setMeasurements({ ...measurements, [f.key]: Number(e.target.value) })
                    }
                    className="w-16 border bg-white px-2 py-1.5 text-right text-sm tabular-nums hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
                  />
                  <span className="text-xs text-stone-400">cm</span>
                </div>
              </div>
            </div>
          ))}
        </div>

        {/* Profile for the trained fit model */}
        <div className="mt-8 border-t pt-6 hairline">
          <div className="flex items-center gap-2 text-[#1a1714]">
            <BrainCircuit className="h-4 w-4" />
            <span className="eyebrow">For the trained fit model</span>
          </div>
          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
            <NumberField
              label="Height"
              unit="cm"
              min={140}
              max={200}
              value={profile.heightCm}
              onChange={(v) => setProfile({ ...profile, heightCm: v })}
            />
            <NumberField
              label="Weight"
              unit="kg"
              min={40}
              max={160}
              value={profile.weightKg}
              onChange={(v) => setProfile({ ...profile, weightKg: v })}
            />
            <div>
              <label className="text-sm font-medium text-[#1a1714]">Body type</label>
              <select
                value={profile.bodyType}
                onChange={(e) => setProfile({ ...profile, bodyType: e.target.value })}
                className="mt-2 w-full border bg-white px-2 py-2 text-sm capitalize hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
              >
                {BODY_TYPES.map((b) => (
                  <option key={b} value={b} className="capitalize">
                    {b}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={onSubmit}
          disabled={loading}
          className="mt-9 flex w-full items-center justify-center gap-2 bg-[#1a1714] py-3.5 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:opacity-60"
        >
          {loading ? 'Analysing…' : 'Recommend my size'}
        </button>
        <p className="mt-3 text-center text-[0.7rem] text-stone-400">
          Your details are used only to compute fit and are stored on this device.
        </p>
      </div>
    </div>
  );
}

/* --------------------------- Result step --------------------------- */

function ResultStep({
  product,
  result,
  fitPred,
  inStock,
  onEdit,
  onRecompute,
  onApply,
}: {
  product: Product;
  result: SizeRecommendation;
  fitPred: FitPrediction | null;
  inStock?: string[];
  onEdit: () => void;
  onRecompute: () => void;
  onApply: (size: Size) => void;
}) {
  const sizeRow = product.sizeChart;

  return (
    <div className="grid flex-1 grid-cols-1 overflow-y-auto md:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
      {/* Left: your fit numbers */}
      <div className="border-b bg-[#f5f5f5] px-6 py-8 hairline md:border-b-0 md:border-r">
        <button
          type="button"
          onClick={onEdit}
          className="mb-6 flex items-center gap-1 text-xs text-stone-500 hover:text-[#1a1714]"
        >
          <ChevronLeft className="h-4 w-4" /> Edit measurements
        </button>

        <div className="flex gap-6 text-sm">
          <span className="border-b-2 border-transparent pb-1 text-stone-400">
            Size guide {result.recommendedSize}
          </span>
          <span className="border-b-2 border-[#1a1714] pb-1 font-medium text-[#1a1714]">
            Your fit
          </span>
        </div>

        <div className="mt-6 space-y-4">
          {result.lines.map((line) => {
            const meta = STATUS_META[line.status];
            return (
              <div key={line.label} className="rounded-sm border bg-white p-4 hairline">
                <div className="flex items-baseline justify-between">
                  <span className="text-sm font-medium text-[#1a1714]">{line.label}</span>
                  <span className="text-sm font-semibold text-[#1a1714] tabular-nums">
                    {line.recommended[0]} – {line.recommended[1]}
                    <span className="ml-1 text-xs font-normal text-stone-400">cm</span>
                  </span>
                </div>
                <div className="mt-2 flex items-center justify-between">
                  <span className="text-xs italic text-stone-500">Your measure</span>
                  <span className="flex items-center gap-1.5 text-sm tabular-nums">
                    <span
                      className="inline-block h-2 w-2 rounded-full"
                      style={{ backgroundColor: meta.color }}
                    />
                    {line.yours} cm
                  </span>
                </div>
              </div>
            );
          })}
        </div>

        <p className="mt-5 text-center text-xs text-stone-400">
          Recommended body measurements for size {result.recommendedSize}
        </p>
      </div>

      {/* Right: recommendation + body viz */}
      <div className="px-6 py-8 sm:px-10">
        <div className="flex items-start justify-between">
          <div>
            <p className="display text-5xl leading-none text-[#1a1714]">{result.recommendedSize}</p>
            <p className="eyebrow mt-2 text-stone-500">Recommended size</p>
          </div>
          <SourceBadge source={result.source} confidence={result.confidence} />
        </div>

        <BodyViz lines={result.lines} />

        {/* Size selector */}
        <div className="mt-6 flex flex-wrap items-center justify-center gap-2">
          {sizeRow.map((r) => r.size).map((size) => {
            const row = sizeRow.find((r) => r.size === size);
            const disabled = row ? !row.inStock || (inStock ? !inStock.includes(size.toUpperCase()) : false) : true;
            const selected = size === result.recommendedSize;
            return (
              <button
                key={size}
                type="button"
                disabled={disabled}
                onClick={() => onApply(size)}
                className={`h-11 w-14 border text-sm font-medium transition-colors hairline ${
                  selected
                    ? 'border-[#1a1714] bg-[#1a1714] text-[#ffffff]'
                    : disabled
                      ? 'cursor-not-allowed border-dashed text-stone-300'
                      : 'bg-white text-[#1a1714] hover:border-[#1a1714]'
                }`}
              >
                {size}
              </button>
            );
          })}
        </div>

        <div className="mt-6 flex items-center gap-3">
          <button
            type="button"
            onClick={onRecompute}
            aria-label="Recompute"
            className="flex h-12 w-12 items-center justify-center border text-stone-500 hover:text-[#1a1714] hairline"
          >
            <RotateCcw className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => onApply(result.recommendedSize)}
            disabled={result.recommendedAvailable === false}
            className="flex-1 bg-[#1a1714] py-3.5 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:bg-stone-400"
          >
            {result.recommendedAvailable === false
              ? `Size ${result.recommendedSize} is sold out in this colour`
              : `Use size ${result.recommendedSize}`}
          </button>
        </div>
        {result.alternativeSize && (
          <p className="mt-3 text-center text-xs text-stone-500">
            {result.recommendedAvailable === false
              ? `Closest size in stock: ${result.alternativeSize}.`
              : result.alternativeDirection === 'larger'
                ? `Prefer a looser fit? Size ${result.alternativeSize} also works.`
                : `Prefer a closer fit? Size ${result.alternativeSize} also works.`}
          </p>
        )}

        {fitPred && (
          <TrainedFitPanel
            pred={fitPred}
            size={result.recommendedSize}
            sizes={sizeRow.map((r) => r.size)}
          />
        )}
      </div>
    </div>
  );
}

/** Shows the trained Logistic Regression fit prediction for the recommended size. */
function TrainedFitPanel({ pred, size, sizes }: { pred: FitPrediction; size: Size; sizes: Size[] }) {
  const pct = (v: number) => Math.round(v * 100);
  const i = sizes.indexOf(size);
  const p = pred.probabilities;
  const verdict =
    p.large > p.fit && p.large > p.small
      ? `For your height, weight and build, size ${size} is likely to feel roomy.${
          i > 0 ? ` For a closer fit, try ${sizes[i - 1]}.` : ''
        }`
      : p.small > p.fit && p.small > p.large
        ? `For your height, weight and build, size ${size} is likely to feel snug.${
            i < sizes.length - 1 ? ` For more room, try ${sizes[i + 1]}.` : ''
          }`
        : `For your height, weight and build, size ${size} is most likely true to size.`;
  const bars: { key: 'small' | 'fit' | 'large'; label: string; color: string }[] = [
    { key: 'small', label: 'Runs small', color: '#737373' },
    { key: 'fit', label: 'True to size', color: '#1a1714' },
    { key: 'large', label: 'Runs large', color: '#a3a3a3' },
  ];
  const m = pred.model_metrics;

  return (
    <div className="mt-6 rounded-sm border bg-white p-4 hairline">
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-1.5 text-sm font-semibold text-[#1a1714]">
          <BrainCircuit className="h-4 w-4 text-[#1a1714]" /> Trained fit model · size {size}
        </span>
        <span
          className="flex items-center gap-1 rounded-sm border px-2 py-0.5 text-[0.62rem] font-medium uppercase tracking-wider hairline"
          title={`${pred.method}, trained on ${m.trained_on_rows.toLocaleString()} ${m.dataset} rentals`}
        >
          <span className="h-1.5 w-1.5 rounded-full bg-[#1a1714]" /> Trained model
        </span>
      </div>

      <div className="mt-3 space-y-2">
        {bars.map((b) => (
          <div key={b.key} className="flex items-center gap-2">
            <span className="w-24 shrink-0 text-xs text-stone-600">{b.label}</span>
            <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#f5f5f5]">
              <div
                className="h-full rounded-full"
                style={{ width: `${pct(pred.probabilities[b.key])}%`, backgroundColor: b.color }}
              />
            </div>
            <span className="w-9 text-right text-xs tabular-nums text-[#1a1714]">
              {pct(pred.probabilities[b.key])}%
            </span>
          </div>
        ))}
      </div>

      <p className="mt-3 text-xs text-[#1a1714]">{verdict}</p>
      <p className="mt-2 text-[0.68rem] leading-relaxed text-stone-400">
        {pred.model} trained on {m.trained_on_rows.toLocaleString()} RentTheRunway rentals,{' '}
        {pct(m.accuracy)}% accuracy. A guide based on body shape, not a fit guarantee.
      </p>
    </div>
  );
}

function NumberField({
  label,
  unit,
  min,
  max,
  value,
  onChange,
}: {
  label: string;
  unit: string;
  min: number;
  max: number;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div>
      <label className="text-sm font-medium text-[#1a1714]">{label}</label>
      <div className="mt-2 flex items-center gap-1">
        <input
          type="number"
          min={min}
          max={max}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          className="w-full border bg-white px-2 py-2 text-right text-sm tabular-nums hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
        />
        <span className="text-xs text-stone-400">{unit}</span>
      </div>
    </div>
  );
}

function SourceBadge({ source, confidence }: { source: 'model' | 'heuristic'; confidence: number }) {
  const isModel = source === 'model';
  return (
    <div
      className="flex flex-col items-end gap-1 rounded-sm border px-3 py-2 text-right hairline"
      title={isModel ? 'Served live by the SAFWA API (size-chart engine)' : 'On-device size-chart estimate — start the backend for the live API'}
    >
      <span className="flex items-center gap-1.5 text-[0.7rem] font-medium uppercase tracking-wider">
        <span
          className="h-1.5 w-1.5 rounded-full"
          style={{ backgroundColor: isModel ? '#1a1714' : '#737373' }}
        />
        {isModel ? 'Live · API' : 'On-device estimate'}
      </span>
      <span className="text-[0.7rem] text-stone-500 tabular-nums">
        {Math.round(confidence * 100)}% match
      </span>
    </div>
  );
}

/** Minimal torso silhouette with chest/waist/hips bands and fit pills. */
function BodyViz({ lines }: { lines: SizeRecommendation['lines'] }) {
  const byLabel = (l: string) => lines.find((x) => x.label === l);
  const bands = [
    { label: 'Chest', y: 150 },
    { label: 'Waist', y: 232 },
    { label: 'Hips', y: 300 },
  ].filter((b) => lines.some((l) => l.label === b.label));

  return (
    <div className="relative mx-auto mt-6 flex max-w-sm justify-center">
      <svg viewBox="0 0 320 420" className="w-full" role="img" aria-label="Fit visualization">
        {/* Torso silhouette */}
        <path
          d="M118 44c0-13 11-24 42-24s42 11 42 24c22 6 40 18 46 44l12 60c2 10-5 15-14 13l-26-7-6 182c-1 10-9 14-20 14h-29l-5-120h-6l-5 120h-29c-11 0-19-4-20-14l-6-182-26 7c-9 2-16-3-14-13l12-60c6-26 24-38 46-44Z"
          fill="#e5e5e5"
          stroke="#d4d4d4"
          strokeWidth="1.5"
        />
        {/* Head */}
        <circle cx="160" cy="26" r="2" fill="none" />
        {bands.map((b) => {
          const line = byLabel(b.label);
          const meta = line ? STATUS_META[line.status] : STATUS_META.perfect;
          return (
            <g key={b.label}>
              <line
                x1="74"
                y1={b.y}
                x2="246"
                y2={b.y}
                stroke={meta.color}
                strokeWidth="3"
                strokeLinecap="round"
              />
              <circle cx="246" cy={b.y} r="4" fill={meta.color} />
            </g>
          );
        })}
      </svg>

      {/* Fit pills positioned next to bands */}
      <div className="pointer-events-none absolute inset-0">
        {bands.map((b) => {
          const line = byLabel(b.label);
          const meta = line ? STATUS_META[line.status] : STATUS_META.perfect;
          const topPct = (b.y / 420) * 100;
          return (
            <span
              key={b.label}
              className="absolute -translate-y-1/2 rounded-full px-2.5 py-1 text-[0.7rem] font-medium"
              style={{
                top: `${topPct}%`,
                right: '2%',
                backgroundColor: meta.soft,
                color: meta.color,
              }}
            >
              {meta.label}
            </span>
          );
        })}
      </div>
    </div>
  );
}
