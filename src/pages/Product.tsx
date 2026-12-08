import { useEffect, useMemo, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Heart,
  Star,
} from 'lucide-react';
import { getProduct, imagesFor, type Size } from '../data/products';
import { Link, useRouter } from '../lib/router';
import { useCart } from '../lib/cart';
import { useWishlist } from '../lib/wishlist';
import { money } from '../lib/format';
import { ProductMedia } from '../components/ProductMedia';
import { ProductCard } from '../components/ProductCard';
import { ProductReviews } from '../components/ProductReviews';
import { SizeAdvisorModal } from '../components/SizeAdvisorModal';
import { SizeGuideModal } from '../components/SizeGuideModal';
import { ColourMatchModal } from '../components/ColourMatchModal';
import {
  matchColors,
  recommend,
  type ColorMatchResult,
  type ColorMode,
  type RecommendResult,
} from '../api/safwa';

export function Product() {
  const { path, navigate } = useRouter();
  const id = path.split('/')[2] ?? '';
  // Optional colourway in the URL: #/product/<id>/<colour> (set by the card that was clicked).
  const urlColor = decodeURIComponent(path.split('/')[3] ?? '');
  // Memoise by id: custom products hydrate to a fresh object each call, which would
  // otherwise churn the effects below.
  const product = useMemo(() => getProduct(id), [id]);

  const [imgIndex, setImgIndex] = useState(0);
  const initialColor = (p: typeof product) =>
    p?.colors.find((c) => c.name.toLowerCase() === urlColor.toLowerCase())?.name ?? p?.colors[0]?.name ?? '';
  const [color, setColor] = useState(() => initialColor(product));
  const [size, setSize] = useState<Size | null>(null);
  const [qty, setQty] = useState(1);
  const [subscribe, setSubscribe] = useState(false);
  const [advisorOpen, setAdvisorOpen] = useState(false);
  const [guideOpen, setGuideOpen] = useState(false);
  const [matchOpen, setMatchOpen] = useState(false);
  const [colorMode, setColorMode] = useState<ColorMode>('best');
  const [match, setMatch] = useState<ColorMatchResult | null>(null);
  const [recs, setRecs] = useState<RecommendResult | null>(null);

  const { add } = useCart();
  const { has: wished, toggle: toggleWish } = useWishlist();

  useEffect(() => {
    setImgIndex(0);
    setColor(initialColor(product));
    setSize(null);
    setQty(1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, product]);

  // Preload every colourway's photos so switching colour is instant (no stale image).
  useEffect(() => {
    product?.colors.forEach((c) => c.images?.forEach((src) => (new Image().src = src)));
  }, [product]);

  /** Select a colourway and reflect it in the URL (shareable, no history spam). */
  const pickColor = (name: string) => {
    setColor(name);
    setImgIndex(0);
    const next = product?.colors.find((c) => c.name === name);
    if (size && next?.sizesInStock && !next.sizesInStock.includes(size.toUpperCase())) setSize(null);
    if (product) {
      window.history.replaceState(null, '', `#/product/${product.id}/${encodeURIComponent(name)}`);
    }
  };

  useEffect(() => {
    if (!product) return;
    let active = true;
    matchColors(product.id, colorMode, color).then((r) => active && setMatch(r));
    return () => {
      active = false;
    };
  }, [product, colorMode, color]);

  useEffect(() => {
    if (!product) return;
    let active = true;
    recommend(product.id).then((r) => active && setRecs(r));
    return () => {
      active = false;
    };
  }, [product]);

  // The gallery shows the selected colourway's own photos.
  const gallery = useMemo(() => (product ? imagesFor(product, color) : []), [product, color]);
  const imageCount = Math.max(gallery.length, 1);

  if (!product) {
    return (
      <div className="mx-auto max-w-[1440px] px-6 py-24 text-center">
        <p className="display text-3xl text-[#1a1714]">Piece not found</p>
        <Link to="/shop/new" className="mt-4 inline-block border-b border-[#1a1714] pb-0.5 text-sm">
          Back to shop
        </Link>
      </div>
    );
  }

  const unitPrice = subscribe ? Math.round(product.priceUsd * 0.85) : product.priceUsd;

  // Live stock for the selected colourway (from the Outfitters feed).
  const colourway = product.colors.find((c) => c.name === color);
  const colourSoldOut = colourway?.available === false;
  const sizeAvailable = (s: string) => {
    const row = product.sizeChart.find((r) => r.size === s);
    if (!row?.inStock) return false;
    return colourway?.sizesInStock ? colourway.sizesInStock.includes(s.toUpperCase()) : true;
  };

  const handleAdd = () => {
    const chosen = size ?? product.sizeChart.map((r) => r.size).find(sizeAvailable) ?? 'M';
    add(product.id, chosen, color, qty);
  };

  return (
    <div className="rise">
      <div className="mx-auto max-w-[1440px] px-4 py-8 sm:px-6 lg:px-10">
        <nav className="flex items-center gap-2 text-xs text-stone-400">
          <Link to="/" className="hover:text-[#1a1714]">Home</Link>
          <span>/</span>
          <Link to={`/shop/${product.category.toLowerCase()}`} className="hover:text-[#1a1714]">
            {product.category}
          </Link>
          <span>/</span>
          <span className="text-[#1a1714]">{product.name}</span>
        </nav>

        <div className="mt-6 grid grid-cols-1 gap-10 lg:grid-cols-[1.05fr_1fr] lg:gap-14">
          {/* Gallery */}
          <div>
            <div className="relative aspect-[4/5] overflow-hidden bg-[#f1f1f1]">
              <ProductMedia key={`${color}-${imgIndex}`} product={product} index={imgIndex} colorName={color} />
              <span className="pointer-events-none absolute left-3 top-3 bg-white/90 px-2.5 py-1 text-[0.68rem] font-semibold uppercase tracking-[0.12em] text-[#1a1714] backdrop-blur">
                {color}
              </span>
              {imageCount > 1 && (
                <>
                  <button
                    type="button"
                    aria-label="Previous image"
                    onClick={() => setImgIndex((i) => (i - 1 + imageCount) % imageCount)}
                    className="absolute left-3 top-1/2 flex h-10 w-10 -translate-y-1/2 items-center justify-center rounded-full bg-white/85 text-[#1a1714] backdrop-blur hover:bg-white"
                  >
                    <ChevronLeft className="h-5 w-5" />
                  </button>
                  <button
                    type="button"
                    aria-label="Next image"
                    onClick={() => setImgIndex((i) => (i + 1) % imageCount)}
                    className="absolute right-3 top-1/2 flex h-10 w-10 -translate-y-1/2 items-center justify-center rounded-full bg-white/85 text-[#1a1714] backdrop-blur hover:bg-white"
                  >
                    <ChevronRight className="h-5 w-5" />
                  </button>
                  <div className="absolute bottom-3 left-1/2 flex -translate-x-1/2 gap-1.5">
                    {Array.from({ length: imageCount }).map((_, i) => (
                      <span
                        key={i}
                        className={`h-1.5 rounded-full transition-all ${
                          i === imgIndex ? 'w-5 bg-[#1a1714]' : 'w-1.5 bg-[#1a1714]/30'
                        }`}
                      />
                    ))}
                  </div>
                </>
              )}
            </div>
            {gallery.length > 1 && (
              <div className="no-scrollbar mt-2 flex gap-2 overflow-x-auto">
                {gallery.map((src, i) => (
                  <button
                    key={src}
                    type="button"
                    aria-label={`Show image ${i + 1}`}
                    aria-current={i === imgIndex}
                    onClick={() => setImgIndex(i)}
                    className={`aspect-[4/5] w-16 shrink-0 overflow-hidden bg-[#f1f1f1] ring-offset-1 sm:w-20 ${
                      i === imgIndex ? 'ring-2 ring-[#1a1714]' : 'opacity-70 hover:opacity-100'
                    }`}
                  >
                    <img src={src} alt="" loading="lazy" className="h-full w-full object-cover" />
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Details */}
          <div className="lg:py-2">
            <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">{product.name}</h1>
            <p className="mt-2 text-sm text-stone-500">{product.description}</p>

            <div className="mt-4 flex items-center gap-2">
              <Stars rating={product.rating} />
              <span className="text-xs text-stone-500">({product.reviewCount})</span>
            </div>

            <p className="mt-6 flex items-baseline gap-3">
              <span className="display text-3xl text-[#1a1714]">{money(unitPrice)}</span>
              {subscribe ? (
                <span className="text-sm text-stone-400 line-through">{money(product.priceUsd)}</span>
              ) : product.compareAtPrice && product.compareAtPrice > product.priceUsd ? (
                <>
                  <span className="text-sm text-stone-400 line-through">{money(product.compareAtPrice)}</span>
                  <span className="bg-[#1a1714] px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wide text-white">
                    Sale
                  </span>
                </>
              ) : null}
            </p>

            {/* Subscribe & save */}
            <button
              type="button"
              onClick={() => setSubscribe((v) => !v)}
              className="mt-5 flex w-full items-center justify-between gap-3 border bg-[#f5f5f5] px-4 py-3 text-left hairline"
            >
              <span className="flex items-center gap-3">
                <span
                  className={`relative h-5 w-9 rounded-full transition-colors ${
                    subscribe ? 'bg-[#1a1714]' : 'bg-[#d4d4d4]'
                  }`}
                >
                  <span
                    className={`absolute top-0.5 h-4 w-4 rounded-full bg-white transition-all ${
                      subscribe ? 'left-[1.15rem]' : 'left-0.5'
                    }`}
                  />
                </span>
                <span>
                  <span className="block text-sm font-medium text-[#1a1714]">Subscribe and Save 15%</span>
                  <span className="block text-xs text-stone-500">Delivered every 4 weeks · Cancel anytime</span>
                </span>
              </span>
              <span className="bg-[#1a1714] px-2 py-1 text-xs font-semibold text-white">-15%</span>
            </button>

            {/* Color */}
            <div className="mt-7">
              <span className="text-sm font-medium text-[#1a1714]">
                Colour: <span className="font-semibold uppercase tracking-wide">{color}</span>
                {colourSoldOut && <span className="ml-2 text-xs font-semibold text-[#1a1714]">Sold out in this colour</span>}
              </span>
              <div className="mt-3 flex flex-wrap gap-2.5">
                {product.colors.map((c) => {
                  const thumb = c.images?.[0];
                  const selected = color === c.name;
                  return (
                    <button
                      key={c.name}
                      type="button"
                      aria-label={c.name}
                      aria-pressed={selected}
                      title={c.available === false ? `${c.name} — sold out` : c.name}
                      onClick={() => pickColor(c.name)}
                      className={`overflow-hidden transition-all ${
                        thumb ? 'aspect-[4/5] w-14' : 'h-9 w-9 rounded-full'
                      } ${selected ? 'ring-2 ring-[#1a1714] ring-offset-2' : 'ring-1 ring-black/15 hover:ring-black/40'}`}
                      style={thumb ? undefined : { backgroundColor: c.swatch }}
                    >
                      {thumb && (
                        <span className="relative block h-full w-full">
                          <img src={thumb} alt="" loading="lazy" className={`h-full w-full object-cover ${c.available === false ? 'opacity-40' : ''}`} />
                          {c.available === false && (
                            <span className="absolute inset-0 flex items-center justify-center text-[0.5rem] font-bold uppercase text-[#1a1714]">
                              Sold out
                            </span>
                          )}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            <button
              type="button"
              onClick={() => setMatchOpen(true)}
              className="mt-4 flex w-full items-center justify-center gap-2 border border-[#1a1714] bg-[#ffffff] py-3 text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714] transition-colors hover:bg-[#f1f1f1]"
            >
              AI Colour Match
            </button>

            {/* Size */}
            <div className="mt-6">
              <div className="flex items-center justify-between">
                <span className="text-sm font-medium text-[#1a1714]">
                  Size{size ? <>: <span className="font-semibold">{size}</span></> : null}
                </span>
                <button
                  type="button"
                  onClick={() => setGuideOpen(true)}
                  className="flex items-center gap-1.5 text-xs font-semibold text-[#1a1714] underline underline-offset-4 hover:text-[#1a1714]"
                >
                  Size guide
                </button>
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                {product.sizeChart.map((r) => r.size).map((s) => {
                  const disabled = !sizeAvailable(s);
                  return (
                    <button
                      key={s}
                      type="button"
                      disabled={disabled}
                      onClick={() => setSize(s)}
                      className={`h-11 min-w-12 border px-3 text-sm transition-colors hairline ${
                        size === s
                          ? 'border-[#1a1714] bg-[#1a1714] text-[#ffffff]'
                          : disabled
                            ? 'cursor-not-allowed border-dashed text-stone-300'
                            : 'bg-white text-[#1a1714] hover:border-[#1a1714]'
                      }`}
                    >
                      {s}
                    </button>
                  );
                })}
              </div>
              {product.advisor !== false && (
                <button
                  type="button"
                  onClick={() => setAdvisorOpen(true)}
                  className="mt-4 flex w-full items-center justify-center gap-2 border border-[#1a1714] bg-white py-3.5 text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714] transition-colors hover:bg-[#1a1714] hover:text-white"
                >
                  AI Size Finder
                </button>
              )}
            </div>

            {/* Quantity + actions */}
            <div className="mt-7 flex items-center gap-3">
              <div className="flex items-center border hairline">
                <button
                  type="button"
                  aria-label="Decrease quantity"
                  className="px-3 py-3 text-stone-600 hover:text-[#1a1714]"
                  onClick={() => setQty((q) => Math.max(1, q - 1))}
                >
                  −
                </button>
                <span className="w-10 text-center text-sm tabular-nums">{qty}</span>
                <button
                  type="button"
                  aria-label="Increase quantity"
                  className="px-3 py-3 text-stone-600 hover:text-[#1a1714]"
                  onClick={() => setQty((q) => q + 1)}
                >
                  +
                </button>
              </div>
              <button
                type="button"
                onClick={handleAdd}
                disabled={colourSoldOut}
                className="flex-1 bg-[#1a1714] py-3.5 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:bg-stone-400"
              >
                {colourSoldOut ? 'Sold out in this colour' : `Add to Bag — ${money(unitPrice * qty)}`}
              </button>
              <button
                type="button"
                aria-label={wished(product.id) ? 'Remove from wishlist' : 'Add to wishlist'}
                aria-pressed={wished(product.id)}
                onClick={() => toggleWish(product.id)}
                className="flex h-[3.1rem] w-[3.1rem] items-center justify-center border text-[#1a1714] hover:bg-[#f5f5f5] hairline"
              >
                <Heart className={`h-5 w-5 ${wished(product.id) ? 'fill-[#1a1714]' : ''}`} />
              </button>
            </div>

            {/* Try virtually */}
            <Link
              to="/try-virtually"
              onClick={() => {
                try {
                  sessionStorage.setItem('safwa.tryon.product', product.id);
                } catch {
                  /* ignore */
                }
              }}
              className="mt-3 flex items-center justify-center gap-2 border border-[#1a1714] py-3.5 text-sm font-medium uppercase tracking-[0.12em] text-[#1a1714] transition-colors hover:bg-[#f1f1f1]"
            >
              Try Virtually
            </Link>

            {/* Materials */}
            <ul className="mt-7 space-y-1.5 border-t pt-6 text-sm text-stone-600 hairline">
              {product.materials.map((m) => (
                <li key={m} className="flex items-center gap-2">
                  <span className="h-1 w-1 rounded-full bg-stone-400" /> {m}
                </li>
              ))}
            </ul>
          </div>
        </div>

        {/* Complete the look: colour and outfit matching */}
        <section className="mt-20 border-t pt-12 hairline">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <p className="eyebrow text-[#1a1714]">AI colour & outfit matching</p>
              <h2 className="display mt-2 text-3xl text-[#1a1714] sm:text-4xl">Complete the Look</h2>
            </div>
            <div className="flex flex-wrap gap-2">
              {([
                ['contrast', 'Contrast'],
                ['matching', 'Matching'],
                ['best', 'Best AI Match'],
              ] as const).map(([value, label]) => (
                <button
                  key={value}
                  type="button"
                  onClick={() => setColorMode(value)}
                  className={`border px-4 py-2 text-xs font-medium uppercase tracking-[0.1em] transition-colors hairline ${
                    colorMode === value
                      ? 'border-[#1a1714] bg-[#1a1714] text-[#ffffff]'
                      : 'bg-white text-[#1a1714] hover:border-[#1a1714]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {match && (
            <div className="mt-3 flex items-center gap-2 text-xs text-stone-500">
              <SourceDot source={match.source} />
              {match.note}
            </div>
          )}

          <div className="mt-6 grid grid-cols-2 gap-x-5 gap-y-8 lg:grid-cols-4">
            {match?.items.map((p) => (
              <div key={`${p.id}-${match.colours?.[p.id] ?? ''}`}>
                <ProductCard product={p} initialColor={match.colours?.[p.id]} />
                {match.scores?.[p.id] !== undefined && match.source === 'model' && (
                  <p className="mt-1 text-xs text-stone-500">
                    {Math.round(match.scores[p.id] * 100)}% pairing score
                  </p>
                )}
              </div>
            ))}
          </div>
        </section>

        {/* You may also like */}
        {recs && recs.items.length > 0 && (
          <section className="mt-16 border-t pt-12 hairline">
            <h2 className="display text-3xl text-[#1a1714]">You may also like</h2>
            <div className="mt-6 grid grid-cols-2 gap-x-5 gap-y-8 lg:grid-cols-4">
              {recs.items.map((p) => (
                <ProductCard key={p.id} product={p} />
              ))}
            </div>
          </section>
        )}

        {/* Reviews — each scored live by the trained sentiment model */}
        <ProductReviews product={product} />
      </div>

      <SizeAdvisorModal
        product={product}
        open={advisorOpen}
        onClose={() => setAdvisorOpen(false)}
        onApplySize={(s) => setSize(s)}
        inStock={colourway?.sizesInStock}
      />
      <SizeGuideModal
        product={product}
        open={guideOpen}
        onClose={() => setGuideOpen(false)}
        inStock={colourway?.sizesInStock}
      />
      <ColourMatchModal product={product} colour={color} open={matchOpen} onClose={() => setMatchOpen(false)} />
    </div>
  );
}

function Stars({ rating }: { rating: number }) {
  return (
    <span className="flex items-center gap-0.5" aria-label={`${rating} out of 5`}>
      {Array.from({ length: 5 }).map((_, i) => (
        <Star
          key={i}
          className={`h-3.5 w-3.5 ${
            i < Math.round(rating) ? 'fill-[#1a1714] text-[#1a1714]' : 'text-stone-300'
          }`}
        />
      ))}
    </span>
  );
}

function SourceDot({ source }: { source: 'model' | 'heuristic' }) {
  return (
    <span className="inline-flex items-center gap-1.5 font-medium uppercase tracking-wide">
      <span
        className="h-1.5 w-1.5 rounded-full"
        style={{ backgroundColor: source === 'model' ? '#1a1714' : '#737373' }}
      />
      {source === 'model' ? 'Live · API' : 'On-device estimate'}
    </span>
  );
}
