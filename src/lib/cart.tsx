// Cart + size-advisor UI state, shared across pages via context.

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { getProduct, type Product, type Size } from '../data/products';

export interface CartLine {
  productId: string;
  size: Size;
  colorName: string;
  qty: number;
}

export interface CartLineResolved extends CartLine {
  product: Product;
  lineTotal: number;
}

interface CartState {
  lines: CartLine[];
  resolved: CartLineResolved[];
  count: number;
  subtotal: number;
  isOpen: boolean;
  add: (productId: string, size: Size, colorName: string, qty?: number) => void;
  updateQty: (productId: string, size: Size, colorName: string, delta: number) => void;
  remove: (productId: string, size: Size, colorName: string) => void;
  clear: () => void;
  open: () => void;
  close: () => void;
}

const CartContext = createContext<CartState | null>(null);
const STORAGE_KEY = 'safwa.cart.v1';

function sameLine(a: CartLine, productId: string, size: Size, colorName: string) {
  return a.productId === productId && a.size === size && a.colorName === colorName;
}

export function CartProvider({ children }: { children: ReactNode }) {
  const [lines, setLines] = useState<CartLine[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? (JSON.parse(raw) as CartLine[]) : [];
    } catch {
      return [];
    }
  });
  const [isOpen, setOpen] = useState(false);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(lines));
    } catch {
      /* ignore */
    }
  }, [lines]);

  const add = useCallback(
    (productId: string, size: Size, colorName: string, qty = 1) => {
      setLines((prev) => {
        const existing = prev.find((l) => sameLine(l, productId, size, colorName));
        if (existing) {
          return prev.map((l) =>
            sameLine(l, productId, size, colorName) ? { ...l, qty: l.qty + qty } : l,
          );
        }
        return [...prev, { productId, size, colorName, qty }];
      });
      setOpen(true);
    },
    [],
  );

  const updateQty = useCallback(
    (productId: string, size: Size, colorName: string, delta: number) => {
      setLines((prev) =>
        prev
          .map((l) =>
            sameLine(l, productId, size, colorName) ? { ...l, qty: l.qty + delta } : l,
          )
          .filter((l) => l.qty > 0),
      );
    },
    [],
  );

  const remove = useCallback((productId: string, size: Size, colorName: string) => {
    setLines((prev) => prev.filter((l) => !sameLine(l, productId, size, colorName)));
  }, []);

  const clear = useCallback(() => setLines([]), []);
  const open = useCallback(() => setOpen(true), []);
  const close = useCallback(() => setOpen(false), []);

  const resolved = useMemo<CartLineResolved[]>(
    () =>
      lines
        .map((l) => {
          const product = getProduct(l.productId);
          if (!product) return null;
          return { ...l, product, lineTotal: product.priceUsd * l.qty };
        })
        .filter((l): l is CartLineResolved => Boolean(l)),
    [lines],
  );

  const count = resolved.reduce((s, l) => s + l.qty, 0);
  const subtotal = resolved.reduce((s, l) => s + l.lineTotal, 0);

  const value = useMemo<CartState>(
    () => ({
      lines,
      resolved,
      count,
      subtotal,
      isOpen,
      add,
      updateQty,
      remove,
      clear,
      open,
      close,
    }),
    [lines, resolved, count, subtotal, isOpen, add, updateQty, remove, clear, open, close],
  );

  return <CartContext.Provider value={value}>{children}</CartContext.Provider>;
}

export function useCart(): CartState {
  const ctx = useContext(CartContext);
  if (!ctx) throw new Error('useCart must be used within CartProvider');
  return ctx;
}
