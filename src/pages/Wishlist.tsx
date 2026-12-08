import { Heart } from 'lucide-react';
import { useWishlist } from '../lib/wishlist';
import { Link } from '../lib/router';
import { ProductCard } from '../components/ProductCard';

export function Wishlist() {
  const { resolved, count, clear } = useWishlist();

  return (
    <div className="rise mx-auto max-w-[1440px] px-4 py-12 sm:px-6 lg:px-10">
      <nav className="flex items-center gap-2 text-xs text-stone-400">
        <Link to="/" className="hover:text-[#1a1714]">Home</Link>
        <span>/</span>
        <span className="text-[#1a1714]">Wishlist</span>
      </nav>

      <div className="mt-5 flex flex-wrap items-end justify-between gap-4 border-b pb-6 hairline">
        <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">Wishlist</h1>
        <div className="flex items-center gap-4">
          <p className="text-sm text-stone-500">
            {count} {count === 1 ? 'saved piece' : 'saved pieces'}
          </p>
          {count > 0 && (
            <button
              type="button"
              onClick={clear}
              className="text-xs text-stone-400 underline-offset-2 hover:text-[#1a1714] hover:underline"
            >
              Clear all
            </button>
          )}
        </div>
      </div>

      {count > 0 ? (
        <div className="mt-8 grid grid-cols-2 gap-x-5 gap-y-9 lg:grid-cols-4">
          {resolved.map((p) => (
            <ProductCard key={p.id} product={p} />
          ))}
        </div>
      ) : (
        <div className="flex flex-col items-center justify-center gap-4 py-24 text-center">
          <span className="flex h-14 w-14 items-center justify-center rounded-full bg-[#f5f5f5]">
            <Heart className="h-6 w-6 text-stone-400" />
          </span>
          <p className="text-sm text-stone-500">
            Your wishlist is empty. Tap the heart on any piece to save it here.
          </p>
          <Link
            to="/shop/all"
            className="mt-1 bg-[#1a1714] px-6 py-3 text-xs font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90"
          >
            Browse the shop
          </Link>
        </div>
      )}
    </div>
  );
}
