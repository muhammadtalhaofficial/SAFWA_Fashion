import { imagesFor, type Product } from '../data/products';

/**
 * Renders real studio photography when a product has it, otherwise a
 * deliberately styled neutral studio tile (used for companion pieces that
 * complete a look). Both share the same aspect + framing so grids stay even.
 */
export function ProductMedia({
  product,
  index = 0,
  className = '',
  rounded = false,
  colorName,
}: {
  product: Product;
  /** Show this colourway's photos instead of the default ones. */
  colorName?: string;
  index?: number;
  className?: string;
  rounded?: boolean;
}) {
  const imgs = imagesFor(product, colorName);
  const src = imgs[index] ?? imgs[0];
  const radius = rounded ? 'rounded-sm' : '';

  if (src) {
    return (
      <img
        src={src}
        alt={product.name}
        loading="lazy"
        className={`h-full w-full object-cover ${radius} ${className}`}
      />
    );
  }

  // Styled placeholder — warm linen field with swatches and editorial label.
  const base = product.colors[0]?.swatch ?? '#d4d4d4';
  return (
    <div
      className={`relative h-full w-full overflow-hidden ${radius} ${className}`}
      style={{
        background: `linear-gradient(145deg, #f5f5f5 0%, #e5e5e5 55%, ${hexToSoft(base)} 140%)`,
      }}
      aria-label={product.name}
      role="img"
    >
      <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 px-6 text-center">
        <span className="eyebrow text-stone-500">{product.category}</span>
        <span className="display text-2xl text-[#1a1714]">{product.name}</span>
        <div className="mt-1 flex items-center gap-1.5">
          {product.colors.map((c) => (
            <span
              key={c.name}
              className="h-4 w-4 rounded-full ring-1 ring-black/10"
              style={{ backgroundColor: c.swatch }}
            />
          ))}
        </div>
      </div>
      <div className="pointer-events-none absolute -right-6 -top-6 h-24 w-24 rounded-full bg-white/30 blur-2xl" />
    </div>
  );
}

/** Lighten a hex toward linen so placeholder gradients stay soft. */
function hexToSoft(hex: string): string {
  const h = hex.replace('#', '');
  if (h.length !== 6) return 'rgba(207,196,176,0.5)';
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  const mix = (c: number) => Math.round(c + (244 - c) * 0.45);
  return `rgb(${mix(r)}, ${mix(g)}, ${mix(b)})`;
}
