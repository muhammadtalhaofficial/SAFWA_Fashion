import { useState } from 'react';
import { Check, Heart, Plus } from 'lucide-react';
import { imagesFor, type Product } from '../data/products';
import { Link } from '../lib/router';
import { useCart } from '../lib/cart';
import { useWishlist } from '../lib/wishlist';
import { money } from '../lib/format';
import { ProductMedia } from './ProductMedia';

export function ProductCard({
  product,
  compact = true,
  initialColor,
}: {
  product: Product;
  compact?: boolean;
  /** Colourway to show first (e.g. the one the colour model matched). */
  initialColor?: string;
}) {
  const [added, setAdded] = useState(false);
  // Selected colourway: clicking a swatch swaps the card photo (hover shows the next shot).
  const [color, setColor] = useState(
    product.colors.find((c) => c.name === initialColor)?.name ?? product.colors[0]?.name ?? '',
  );
  const photos = imagesFor(product, color);
  const { add } = useCart();
  const { has, toggle } = useWishlist();
  const liked = has(product.id);

  const quickAdd = (e: React.MouseEvent) => {
    e.preventDefault();
    const size = product.sizeChart.find((r) => r.inStock)?.size ?? 'M';
    add(product.id, size, color, 1);
    setAdded(true);
    setTimeout(() => setAdded(false), 1600);
  };

  return (
    <div className="group flex flex-col">
      <div className="relative">
        <Link
          to={`/product/${product.id}/${encodeURIComponent(color)}`}
          className={`block aspect-[4/5] overflow-hidden ${compact ? 'bg-[#f1f1f1]' : 'lift rounded-sm bg-[#e5e5e5]'}`}
        >
          <div className="relative h-full w-full transition-transform duration-700 ease-out group-hover:scale-[1.03]">
            <ProductMedia key={color} product={product} colorName={color} />
            {photos[1] && (
              <img
                src={photos[1]}
                alt=""
                loading="lazy"
                className="absolute inset-0 h-full w-full object-cover opacity-0 transition-opacity duration-500 group-hover:opacity-100"
              />
            )}
          </div>
        </Link>

        <div className="pointer-events-none absolute left-3 top-3 flex flex-col gap-1.5">
          {product.isNew && (
            <span className="bg-[#1a1714] px-2 py-1 text-[0.6rem] font-semibold uppercase tracking-[0.15em] text-[#ffffff]">
              New
            </span>
          )}
          {product.compareAtPrice && product.compareAtPrice > product.priceUsd && (
            <span className="bg-[#1a1714] px-2 py-1 text-[0.6rem] font-semibold uppercase tracking-[0.15em] text-[#ffffff]">
              Sale
            </span>
          )}
        </div>

        <button
          type="button"
          aria-label={liked ? 'Remove from wishlist' : 'Add to wishlist'}
          aria-pressed={liked}
          onClick={() => toggle(product.id)}
          className={`absolute right-3 top-3 flex h-9 w-9 items-center justify-center rounded-full bg-white/80 text-[#1a1714] backdrop-blur transition-all hover:bg-white focus-visible:opacity-100 ${
            liked ? 'opacity-100' : 'opacity-0 group-hover:opacity-100'
          }`}
        >
          <Heart className={`h-4 w-4 ${liked ? 'fill-[#1a1714]' : ''}`} />
        </button>

        {/* Hover-reveal quick add */}
        <button
          type="button"
          onClick={quickAdd}
          aria-label={`Quick add ${product.name} to bag`}
          className="absolute inset-x-2 bottom-2 flex translate-y-3 items-center justify-center gap-1.5 rounded-sm bg-[#1a1714]/92 py-2.5 text-[0.68rem] font-medium uppercase tracking-[0.14em] text-[#ffffff] opacity-0 backdrop-blur transition-all duration-300 hover:bg-[#1a1714] group-hover:translate-y-0 group-hover:opacity-100 focus-visible:translate-y-0 focus-visible:opacity-100"
        >
          {added ? (<><Check className="h-3.5 w-3.5" /> Added to bag</>) : (<><Plus className="h-3.5 w-3.5" /> Quick add</>)}
        </button>
      </div>

      {compact ? (
        <div className="mt-2.5 px-0.5">
          <Link
            to={`/product/${product.id}/${encodeURIComponent(color)}`}
            className="line-clamp-1 text-[0.74rem] font-semibold uppercase tracking-[0.04em] text-[#1a1714] hover:underline"
          >
            {product.name}
          </Link>
          <p className="mt-0.5 line-clamp-1 text-[0.66rem] uppercase tracking-[0.06em] text-stone-500">
            {product.gender} · {product.category}
          </p>
          <p className="mt-1 text-[0.8rem] font-semibold tabular-nums">
            {product.compareAtPrice && product.compareAtPrice > product.priceUsd ? (
              <>
                <span className="text-[#1a1714]">{money(product.priceUsd)}</span>
                <span className="ml-1.5 text-[0.7rem] font-normal text-stone-400 line-through">
                  {money(product.compareAtPrice)}
                </span>
              </>
            ) : (
              <span className="text-[#1a1714]">{money(product.priceUsd)}</span>
            )}
          </p>
          <div className="mt-1.5 flex items-center gap-1.5">
            {product.colors.map((c) => (
              <button
                key={c.name}
                type="button"
                title={c.name}
                aria-label={`${product.name} in ${c.name}`}
                aria-pressed={color === c.name}
                onClick={() => setColor(c.name)}
                className={`h-3.5 w-3.5 ring-1 ring-offset-1 transition-shadow ${
                  color === c.name ? 'ring-[#1a1714]' : 'ring-black/15 hover:ring-black/50'
                }`}
                style={{ backgroundColor: c.swatch }}
              />
            ))}
          </div>
        </div>
      ) : (
        <>
          <div className="mt-3 flex items-start justify-between gap-2">
            <div>
              <Link
                to={`/product/${product.id}/${encodeURIComponent(color)}`}
                className="text-[0.92rem] font-medium text-[#1a1714] transition-colors hover:text-[#1a1714]"
              >
                {product.name}
              </Link>
              <p className="mt-0.5 text-[0.78rem] text-stone-500">{product.tagline}</p>
            </div>
            <span className="shrink-0 text-[0.9rem] tabular-nums">
              {product.compareAtPrice && product.compareAtPrice > product.priceUsd ? (
                <>
                  <span className="font-medium text-[#1a1714]">{money(product.priceUsd)}</span>
                  <span className="ml-1.5 text-xs text-stone-400 line-through">{money(product.compareAtPrice)}</span>
                </>
              ) : (
                <span className="text-[#1a1714]">{money(product.priceUsd)}</span>
              )}
            </span>
          </div>

          <div className="mt-2 flex items-center gap-1.5">
            {product.colors.map((c) => (
              <span
                key={c.name}
                title={c.name}
                className="h-3.5 w-3.5 rounded-full ring-1 ring-black/15"
                style={{ backgroundColor: c.swatch }}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
}
