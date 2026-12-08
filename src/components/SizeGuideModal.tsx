import { useEffect, useState } from 'react';
import { Ruler, X } from 'lucide-react';
import type { Product } from '../data/products';

/** EU shoe size → UK size and foot length (cm), standard conversion. */
const SHOE_TABLE: Record<string, [string, string]> = {
  '36': ['3.5', '22.5'], '37': ['4', '23.2'], '38': ['5', '23.8'], '39': ['6', '24.5'],
  '40': ['6.5', '25.1'], '41': ['7.5', '25.8'], '42': ['8', '26.5'], '43': ['9', '27.1'],
  '44': ['9.5', '27.8'], '45': ['10.5', '28.5'], '46': ['11', '29.1'],
};

const inch = (cm: number) => (cm / 2.54).toFixed(1);

/** Size guide built from the product's own size chart (cm / inches). */
export function SizeGuideModal({
  product,
  open,
  onClose,
  inStock,
}: {
  product: Product;
  open: boolean;
  onClose: () => void;
  /** Sizes in stock for the selected colour (marks the table). */
  inStock?: string[];
}) {
  const [unit, setUnit] = useState<'cm' | 'in'>('cm');

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const rows = product.sizeChart;
  const sizes = rows.map((r) => r.size);
  const isShoe = product.category === 'Footwear' || sizes.every((s) => SHOE_TABLE[s]);
  const isFree = sizes.every((s) => s === 'FREE');
  const isWaist = !isShoe && sizes.every((s) => /^\d+$/.test(s));
  const fmt = (r: [number, number]) =>
    unit === 'cm' ? `${r[0]}–${r[1]}` : `${inch(r[0])}–${inch(r[1])}`;
  const stockNote = (s: string) => (inStock && !inStock.includes(s) ? ' · sold out' : '');

  return (
    <div className="fixed inset-0 z-[60] flex items-end justify-center bg-black/40 sm:items-center" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Size guide"
        onClick={(e) => e.stopPropagation()}
        className="rise max-h-[90vh] w-full max-w-xl overflow-y-auto bg-white p-6 sm:p-8"
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.14em] text-stone-500">
              <Ruler className="h-4 w-4" /> Size guide
            </p>
            <h2 className="mt-1 text-2xl font-medium tracking-tight text-[#1a1714]">{product.name}</h2>
          </div>
          <button type="button" onClick={onClose} aria-label="Close size guide" className="p-1 text-stone-500 hover:text-[#1a1714]">
            <X className="h-5 w-5" />
          </button>
        </div>

        {isFree ? (
          <p className="mt-6 text-sm text-stone-600">One size — designed to fit most.</p>
        ) : (
          <>
            {!isShoe && (
              <div className="mt-5 inline-flex rounded-full bg-[#f1f1f1] p-1 text-xs font-semibold">
                {(['cm', 'in'] as const).map((u) => (
                  <button
                    key={u}
                    type="button"
                    onClick={() => setUnit(u)}
                    aria-pressed={unit === u}
                    className={`rounded-full px-4 py-1.5 uppercase ${unit === u ? 'bg-[#1a1714] text-white' : 'text-stone-600'}`}
                  >
                    {u}
                  </button>
                ))}
              </div>
            )}

            <table className="mt-4 w-full border-collapse text-sm">
              <thead>
                <tr className="border-b text-left text-xs uppercase tracking-wider text-stone-500 hairline">
                  <th className="py-2 pr-2">Size</th>
                  {isShoe ? (
                    <>
                      <th className="py-2 pr-2">UK</th>
                      <th className="py-2">Foot length (cm)</th>
                    </>
                  ) : (
                    <>
                      {!isWaist && <th className="py-2 pr-2">Chest</th>}
                      <th className="py-2 pr-2">Waist</th>
                      <th className="py-2">Hips</th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.size} className="border-b hairline">
                    <td className="py-2.5 pr-2 font-semibold text-[#1a1714]">
                      {isShoe ? `EU ${r.size}` : isWaist ? `W${r.size}` : r.size}
                      <span className="font-normal text-[#1a1714]">{stockNote(r.size)}</span>
                    </td>
                    {isShoe ? (
                      <>
                        <td className="py-2.5 pr-2 tabular-nums">{SHOE_TABLE[r.size]?.[0] ?? '—'}</td>
                        <td className="py-2.5 tabular-nums">{SHOE_TABLE[r.size]?.[1] ?? '—'}</td>
                      </>
                    ) : (
                      <>
                        {!isWaist && <td className="py-2.5 pr-2 tabular-nums">{fmt(r.chest)}</td>}
                        <td className="py-2.5 pr-2 tabular-nums">{fmt(r.waist)}</td>
                        <td className="py-2.5 tabular-nums">{fmt(r.hips)}</td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-2 text-xs text-stone-400">
              {isShoe ? 'Measure your foot heel to toe, standing.' : `Body measurements in ${unit === 'cm' ? 'centimetres' : 'inches'}.`}
            </p>
          </>
        )}

        {!isShoe && !isFree && (
          <div className="mt-6 grid gap-3 bg-[#f7f7f5] p-4 text-xs leading-relaxed text-stone-600 sm:grid-cols-3">
            <p><b className="text-[#1a1714]">Chest</b> — around the fullest part, under the arms.</p>
            <p><b className="text-[#1a1714]">Waist</b> — around your natural waistline.</p>
            <p><b className="text-[#1a1714]">Hips</b> — around the widest part of the hips.</p>
          </div>
        )}
        {product.materials[0] && (
          <p className="mt-4 text-xs text-stone-500">Fit: {product.materials[0]}. Between sizes? Size up for a looser feel.</p>
        )}
      </div>
    </div>
  );
}
