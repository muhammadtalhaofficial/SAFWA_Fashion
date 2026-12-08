import { useEffect } from 'react';
import { Minus, Plus, ShoppingBag, X } from 'lucide-react';
import { useCart } from '../lib/cart';
import { useRouter } from '../lib/router';
import { money } from '../lib/format';
import { ProductMedia } from './ProductMedia';

export function CartDrawer() {
  const { isOpen, close, resolved, count, subtotal, updateQty, remove } = useCart();
  const { navigate } = useRouter();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && close();
    if (isOpen) window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isOpen, close]);

  return (
    <>
      {/* Scrim */}
      <div
        aria-hidden={!isOpen}
        onClick={close}
        className={`fixed inset-0 z-50 bg-[#1a1714]/40 transition-opacity ${
          isOpen ? 'opacity-100' : 'pointer-events-none opacity-0'
        }`}
      />

      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Shopping bag"
        aria-hidden={!isOpen}
        className={`fixed right-0 top-0 z-50 flex h-full w-full max-w-md flex-col bg-[#ffffff] shadow-2xl transition-transform duration-300 ease-out ${
          isOpen ? 'translate-x-0' : 'pointer-events-none translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between border-b px-5 py-4 hairline">
          <p className="flex items-center gap-2 text-sm font-semibold uppercase tracking-[0.12em]">
            <ShoppingBag className="h-4 w-4" /> Your Bag ({count})
          </p>
          <button type="button" aria-label="Close bag" onClick={close}>
            <X className="h-5 w-5" />
          </button>
        </div>

        {resolved.length === 0 ? (
          <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 text-center">
            <ShoppingBag className="h-8 w-8 text-stone-400" strokeWidth={1.2} />
            <p className="text-sm text-stone-500">Your bag is empty.</p>
          </div>
        ) : (
          <div className="flex-1 overflow-y-auto px-5 py-4">
            <ul className="space-y-5">
              {resolved.map((line) => (
                <li key={`${line.productId}-${line.size}-${line.colorName}`} className="flex gap-4">
                  <div className="h-24 w-20 shrink-0 overflow-hidden bg-[#e5e5e5]">
                    <ProductMedia product={line.product} colorName={line.colorName} />
                  </div>
                  <div className="flex flex-1 flex-col">
                    <div className="flex justify-between gap-2">
                      <p className="text-sm font-medium text-[#1a1714]">{line.product.name}</p>
                      <button
                        type="button"
                        aria-label="Remove item"
                        onClick={() => remove(line.productId, line.size, line.colorName)}
                        className="text-stone-400 hover:text-[#1a1714]"
                      >
                        <X className="h-4 w-4" />
                      </button>
                    </div>
                    <p className="mt-0.5 text-xs text-stone-500">
                      {line.colorName} · Size {line.size}
                    </p>
                    <div className="mt-auto flex items-center justify-between">
                      <div className="flex items-center border hairline">
                        <button
                          type="button"
                          aria-label="Decrease quantity"
                          className="px-2 py-1 text-stone-600 hover:text-[#1a1714]"
                          onClick={() => updateQty(line.productId, line.size, line.colorName, -1)}
                        >
                          <Minus className="h-3.5 w-3.5" />
                        </button>
                        <span className="w-7 text-center text-sm tabular-nums">{line.qty}</span>
                        <button
                          type="button"
                          aria-label="Increase quantity"
                          className="px-2 py-1 text-stone-600 hover:text-[#1a1714]"
                          onClick={() => updateQty(line.productId, line.size, line.colorName, 1)}
                        >
                          <Plus className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      <span className="text-sm text-[#1a1714] tabular-nums">{money(line.lineTotal)}</span>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        )}

        {resolved.length > 0 && (
          <div className="border-t px-5 py-5 hairline">
            <div className="flex items-center justify-between text-sm">
              <span className="text-stone-500">Subtotal</span>
              <span className="font-semibold text-[#1a1714] tabular-nums">{money(subtotal)}</span>
            </div>
            <p className="mt-1 text-xs text-stone-500">
              Shipping & taxes calculated at checkout.
            </p>
            <button
              type="button"
              onClick={() => {
                close();
                navigate('/checkout');
              }}
              className="mt-4 w-full bg-[#1a1714] py-3.5 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90"
            >
              Checkout
            </button>
          </div>
        )}
      </aside>
    </>
  );
}
