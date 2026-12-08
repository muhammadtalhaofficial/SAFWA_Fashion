import { useEffect, useState } from 'react';
import { CheckCircle2, Plus, RefreshCw, Trash2, X, XCircle } from 'lucide-react';
import { getProduct, imagesFor, type Product } from '../data/products';
import { Link } from '../lib/router';
import { money } from '../lib/format';
import {
  colourLook,
  colourSuggest,
  type ColourHit,
  type ColourSuggestion,
  type LookSlotResult,
} from '../api/safwa';

// Mirrors backend/app/services/colour_match.py PALETTE.
const PALETTE: Record<string, string> = {
  White: '#f6f6f3', 'Off White': '#ece5d6', Beige: '#d8c7a8', Stone: '#c9b998', Grey: '#8c8c8c',
  Charcoal: '#36383b', Black: '#161616', Navy: '#1f2a44', Blue: '#2f5fa8', 'Light Blue': '#a9c6e3',
  Denim: '#4a6a92', Green: '#3f8f5a', Olive: '#6b6b3a', Brown: '#5a3b28', Camel: '#b68a5e',
  Burgundy: '#5e1f2a', Red: '#b3262e', Pink: '#e8a7b8', Purple: '#6b4a8a', Mustard: '#c99a2e',
};
const GARMENTS = ['Shirts', 'T-Shirts', 'Polos', 'Sweatshirts', 'Sweaters', 'Outerwear', 'Jeans', 'Trousers', 'Shorts', 'Skirts', 'Dresses', 'Footwear'];

type Tab = 'pair' | 'look';
interface Slot {
  category: string;
  colour: string;
}

export function ColourMatchModal({
  product,
  colour,
  open,
  onClose,
}: {
  product: Product;
  colour: string;
  open: boolean;
  onClose: () => void;
}) {
  const [tab, setTab] = useState<Tab>('pair');

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-[60] flex items-end justify-center bg-black/40 sm:items-center" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="AI Colour Match"
        onClick={(e) => e.stopPropagation()}
        className="rise flex max-h-[92vh] w-full max-w-4xl flex-col bg-white"
      >
        <div className="flex items-start justify-between gap-4 border-b p-5 hairline sm:px-8">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.14em] text-[#1a1714]">AI Colour Match</p>
            <h2 className="mt-1 text-2xl font-medium tracking-tight text-[#1a1714]">
              {tab === 'pair' ? 'What goes with this?' : 'Build your look by colour'}
            </h2>
          </div>
          <button type="button" onClick={onClose} aria-label="Close colour match" className="p-1 text-stone-500 hover:text-[#1a1714]">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div role="tablist" className="flex gap-1 border-b px-5 hairline sm:px-8">
          {([['pair', 'Pair this piece'], ['look', 'Build my look']] as const).map(([v, label]) => (
            <button
              key={v}
              role="tab"
              type="button"
              aria-selected={tab === v}
              onClick={() => setTab(v)}
              className={`-mb-px border-b-2 px-3 py-3 text-xs font-semibold uppercase tracking-[0.12em] ${
                tab === v ? 'border-[#1a1714] text-[#1a1714]' : 'border-transparent text-stone-500 hover:text-[#1a1714]'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="overflow-y-auto p-5 sm:px-8">
          {tab === 'pair' ? (
            <PairTab product={product} colour={colour} onNavigate={onClose} />
          ) : (
            <LookTab product={product} colour={colour} onNavigate={onClose} />
          )}
        </div>
      </div>
    </div>
  );
}

/* ------------------------------ Pair this piece --------------------------- */

function PairTab({ product, colour, onNavigate }: { product: Product; colour: string; onNavigate: () => void }) {
  const [data, setData] = useState<ColourSuggestion | null | undefined>(undefined);
  const [picked, setPicked] = useState<Record<string, number>>({});

  useEffect(() => {
    let active = true;
    setData(undefined);
    colourSuggest(product.id, colour).then((d) => active && setData(d));
    return () => {
      active = false;
    };
  }, [product.id, colour]);

  if (data === undefined) return <Loading label="Finding colours that work with your piece…" />;
  if (data === null) return <Offline />;

  return (
    <div>
      <p className="text-sm text-stone-600">
        Your piece: <b className="text-[#1a1714]">{data.anchor.name}</b> in{' '}
        <b className="text-[#1a1714]">{data.anchor.colour}</b>.{' '}
        {data.anchor.available ? (
          <span className="text-[#1a1714]">In stock.</span>
        ) : (
          <span className="text-[#1a1714]">This colour is sold out. Try Build my look for similar pieces.</span>
        )}{' '}
        Colours are ranked by colour harmony. Only pieces in stock are shown.
      </p>

      <div className="mt-6 space-y-8">
        {data.groups.map((g) => {
          const idx = picked[g.role] ?? 0;
          const chosen = g.colours[idx];
          return (
            <section key={g.role}>
              <div className="flex flex-wrap items-center gap-3">
                <h3 className="w-28 text-sm font-semibold uppercase tracking-[0.1em] text-[#1a1714]">{g.role}</h3>
                {g.colours.map((c, i) => (
                  <button
                    key={c.colour}
                    type="button"
                    onClick={() => setPicked((p) => ({ ...p, [g.role]: i }))}
                    aria-pressed={i === idx}
                    className={`flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium ${
                      i === idx ? 'border-[#1a1714] bg-[#1a1714] text-white' : 'border-stone-300 text-stone-700 hover:border-[#1a1714]'
                    }`}
                  >
                    <span className="h-3.5 w-3.5 rounded-full ring-1 ring-black/20" style={{ backgroundColor: c.hex }} />
                    {c.colour}
                    <span className={`tabular-nums ${i === idx ? 'text-white/70' : 'text-stone-400'}`}>
                      {Math.round(c.score * 100)}%
                    </span>
                  </button>
                ))}
              </div>
              {chosen && <HitGrid hits={chosen.items} onNavigate={onNavigate} />}
            </section>
          );
        })}
      </div>
      <p className="mt-6 text-[0.7rem] text-stone-400">
        Scores come from a colour-harmony rule in CIELAB: neutrals go with everything, and lightness contrast,
        similar hues and complementary hues score higher.
      </p>
    </div>
  );
}

/* ------------------------------- Build my look ---------------------------- */

const defaultSlots = (product: Product, colour: string): Slot[] => {
  const hex = product.colors.find((c) => c.name === colour)?.swatch ?? '#f6f6f3';
  const nearest = Object.entries(PALETTE).sort(
    (a, b) => dist(a[1], hex) - dist(b[1], hex),
  )[0][0];
  const isBottom = ['Jeans', 'Trousers', 'Shorts', 'Skirts'].includes(product.category);
  return isBottom
    ? [{ category: 'Shirts', colour: 'White' }, { category: product.category, colour: nearest }]
    : [{ category: GARMENTS.includes(product.category) ? product.category : 'Shirts', colour: nearest }, { category: 'Trousers', colour: 'Black' }];
};

function dist(a: string, b: string) {
  const n = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const [x, y] = [n(a), n(b)];
  return Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
}

function LookTab({ product, colour, onNavigate }: { product: Product; colour: string; onNavigate: () => void }) {
  const [slots, setSlots] = useState<Slot[]>(() => defaultSlots(product, colour));
  const [gender, setGender] = useState(product.gender === 'Women' ? 'Women' : 'Men');
  const [result, setResult] = useState<LookSlotResult[] | null | undefined>(null);
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true);
    const r = await colourLook(slots, gender);
    setResult(r ? r.slots : undefined);
    setBusy(false);
  };

  const update = (i: number, patch: Partial<Slot>) =>
    setSlots((s) => s.map((x, j) => (j === i ? { ...x, ...patch } : x)));

  return (
    <div>
      <p className="text-sm text-stone-600">
        Pick the colours you love for each piece. The AI checks what is in stock. If a piece is sold out or not stocked,
        it suggests the closest alternatives in the same colour, for example a white tee or hoodie instead of a white shirt.
      </p>

      <div className="mt-4 flex items-center gap-2 text-xs">
        <span className="font-semibold uppercase tracking-wider text-stone-500">Shop</span>
        {['Men', 'Women'].map((g) => (
          <button
            key={g}
            type="button"
            onClick={() => setGender(g)}
            aria-pressed={gender === g}
            className={`rounded-full px-3 py-1 font-semibold ${gender === g ? 'bg-[#1a1714] text-white' : 'bg-[#f1f1f1] text-stone-600'}`}
          >
            {g}
          </button>
        ))}
      </div>

      <div className="mt-4 space-y-3">
        {slots.map((s, i) => (
          <div key={i} className="flex flex-col gap-2 border p-3 hairline sm:flex-row sm:items-center">
            <select
              value={s.category}
              onChange={(e) => update(i, { category: e.target.value })}
              aria-label={`Piece ${i + 1} type`}
              className="border bg-white px-2 py-2 text-sm hairline sm:w-40"
            >
              {GARMENTS.map((g) => (
                <option key={g}>{g}</option>
              ))}
            </select>
            <div className="flex flex-1 flex-wrap gap-1.5" role="radiogroup" aria-label={`Piece ${i + 1} colour`}>
              {Object.entries(PALETTE).map(([name, hex]) => (
                <button
                  key={name}
                  type="button"
                  role="radio"
                  aria-checked={s.colour === name}
                  title={name}
                  aria-label={name}
                  onClick={() => update(i, { colour: name })}
                  className={`h-6 w-6 rounded-full ring-1 ring-offset-1 ${s.colour === name ? 'ring-2 ring-[#1a1714]' : 'ring-black/20'}`}
                  style={{ backgroundColor: hex }}
                />
              ))}
            </div>
            <span className="w-24 text-xs font-semibold text-[#1a1714]">{s.colour}</span>
            {slots.length > 1 && (
              <button
                type="button"
                aria-label={`Remove piece ${i + 1}`}
                onClick={() => setSlots((x) => x.filter((_, j) => j !== i))}
                className="self-end p-1 text-stone-400 hover:text-[#1a1714] sm:self-auto"
              >
                <Trash2 className="h-4 w-4" />
              </button>
            )}
          </div>
        ))}
      </div>

      <div className="mt-3 flex flex-wrap gap-2">
        {slots.length < 4 && (
          <button
            type="button"
            onClick={() => setSlots((s) => [...s, { category: 'Outerwear', colour: 'Black' }])}
            className="flex items-center gap-1.5 border px-3 py-2 text-xs font-semibold uppercase tracking-wider hairline hover:border-[#1a1714]"
          >
            <Plus className="h-3.5 w-3.5" /> Add piece
          </button>
        )}
        <button
          type="button"
          onClick={run}
          disabled={busy}
          className="flex items-center gap-2 bg-[#1a1714] px-5 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-white hover:opacity-90 disabled:opacity-60"
        >
          {busy && <RefreshCw className="h-3.5 w-3.5 animate-spin" />}
          Find my look
        </button>
      </div>

      {result === undefined && <Offline />}
      {result && (
        <div className="mt-6 space-y-7">
          {result.map((r) => (
            <section key={r.request}>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-semibold capitalize text-[#1a1714]">{r.request}</h3>
                <StatusBadge status={r.status} />
              </div>
              <p className="mt-1 text-xs text-stone-600">{r.message}</p>
              {r.soldOut.length > 0 && r.status !== 'available' && (
                <p className="mt-1 text-xs text-[#1a1714]">
                  Sold out: {r.soldOut.map((h) => `${h.name} (${h.colour})`).join(', ')}
                </p>
              )}
              <HitGrid hits={r.items} onNavigate={() => undefined} linkClose={onNavigate} />
            </section>
          ))}
        </div>
      )}
    </div>
  );
}

function StatusBadge({ status }: { status: LookSlotResult['status'] }) {
  if (status === 'available')
    return (
      <span className="flex items-center gap-1 bg-[#f1f1f1] px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wider text-[#1a1714]">
        <CheckCircle2 className="h-3 w-3" /> Available
      </span>
    );
  return (
    <span className="flex items-center gap-1 bg-[#f1f1f1] px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wider text-[#1a1714]">
      <XCircle className="h-3 w-3" /> {status === 'substitute' ? 'Not available, similar pieces' : 'Closest shades'}
    </span>
  );
}

/* --------------------------------- shared --------------------------------- */

function HitGrid({ hits, onNavigate, linkClose }: { hits: ColourHit[]; onNavigate: () => void; linkClose?: () => void }) {
  return (
    <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
      {hits.map((h) => {
        const p = getProduct(h.productId);
        const img = p ? imagesFor(p, h.colour)[0] : undefined;
        return (
          <Link
            key={`${h.productId}-${h.colour}`}
            to={`/product/${h.productId}/${encodeURIComponent(h.colour)}`}
            onClick={linkClose ?? onNavigate}
            className="group block"
          >
            <div className="aspect-[4/5] overflow-hidden bg-[#f1f1f1]">
              {img && <img src={img} alt="" loading="lazy" className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-105" />}
            </div>
            <p className="mt-1.5 line-clamp-1 text-[0.72rem] font-semibold uppercase text-[#1a1714] group-hover:underline">{h.name}</p>
            <p className="flex items-center gap-1.5 text-[0.7rem] text-stone-500">
              <span className="h-2.5 w-2.5 ring-1 ring-black/20" style={{ backgroundColor: h.colourHex }} />
              {h.colour} · {money(h.priceUsd)}
            </p>
            <p className={`text-[0.66rem] font-medium ${h.available ? 'text-[#1a1714]' : 'text-[#1a1714]'}`}>
              {h.available ? `In stock${h.sizesInStock.length ? ` · ${h.sizesInStock.join(', ')}` : ''}` : 'Sold out'}
            </p>
          </Link>
        );
      })}
    </div>
  );
}

function Loading({ label }: { label: string }) {
  return (
    <p className="flex items-center gap-2 py-10 text-sm text-stone-500">
      <RefreshCw className="h-4 w-4 animate-spin" /> {label}
    </p>
  );
}

function Offline() {
  return (
    <p className="mt-4 border border-dashed p-4 text-sm text-stone-500 hairline">
      The AI service is not reachable. Start the backend on port 8001 and try again.
    </p>
  );
}
