import { useMemo, useState } from 'react';
import { CheckCircle2, Lock, ShoppingBag } from 'lucide-react';
import { useCart } from '../lib/cart';
import { useCustomer } from '../lib/customerAuth';
import { Link } from '../lib/router';
import { apiBase, customerAuthHeader } from '../lib/apiBase';
import { fromUsd, money } from '../lib/format';

/** Free shipping from $50, otherwise $5 (stored in rupees like every amount). */
const FREE_SHIPPING_FROM = fromUsd(50);
const SHIPPING_FEE = fromUsd(5);
import { ProductMedia } from '../components/ProductMedia';

interface Confirmation {
  id: string;
  total: number;
  email: string;
}

export function Checkout() {
  const { resolved, subtotal, clear } = useCart();
  const { customer } = useCustomer();
  const [name, setName] = useState(customer?.name ?? '');
  const [email, setEmail] = useState(customer?.email ?? '');
  const [address, setAddress] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [done, setDone] = useState<Confirmation | null>(null);

  const shipping = useMemo(() => (subtotal >= FREE_SHIPPING_FROM || subtotal === 0 ? 0 : SHIPPING_FEE), [subtotal]);
  const total = subtotal + shipping;

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (resolved.length === 0) return;
    setBusy(true);
    setError('');
    try {
      const res = await fetch(`${apiBase()}/api/orders`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...customerAuthHeader() },
        body: JSON.stringify({
          customerName: name,
          email,
          address,
          items: resolved.map((l) => ({
            productId: l.productId,
            name: l.product.name,
            size: l.size,
            colorName: l.colorName,
            qty: l.qty,
            priceUsd: l.product.priceUsd,
          })),
        }),
      });
      if (!res.ok) throw new Error('order failed');
      const order = (await res.json()) as { id: string; total: number };
      setDone({ id: order.id, total: order.total, email });
      clear();
    } catch {
      setError('Could not place the order — is the backend running?');
    } finally {
      setBusy(false);
    }
  };

  /* ----------------------------- Confirmed ----------------------------- */
  if (done) {
    return (
      <div className="rise mx-auto max-w-xl px-4 py-24 text-center sm:px-6">
        <span className="mx-auto flex h-16 w-16 items-center justify-center rounded-full bg-[#f1f1f1]">
          <CheckCircle2 className="h-8 w-8 text-[#1a1714]" />
        </span>
        <h1 className="display mt-6 text-4xl text-[#1a1714]">Order received</h1>
        <p className="mt-3 text-sm text-stone-500">
          Thank you! Your order <span className="font-semibold text-[#1a1714]">{done.id}</span> is
          confirmed{done.email ? <> — a receipt would go to {done.email}</> : null}.
        </p>
        <p className="mt-1 text-sm text-stone-500">
          Total <span className="font-semibold text-[#1a1714] tabular-nums">{money(done.total)}</span>
        </p>
        <p className="mx-auto mt-6 max-w-sm rounded-sm bg-[#f5f5f5] px-4 py-3 text-xs text-stone-500">
          This is a demonstration checkout — no payment was taken and no card details were collected.
        </p>
        <Link
          to="/shop/all"
          className="mt-8 inline-block bg-[#1a1714] px-6 py-3 text-xs font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90"
        >
          Continue shopping
        </Link>
      </div>
    );
  }

  /* ------------------------------- Empty ------------------------------- */
  if (resolved.length === 0) {
    return (
      <div className="rise mx-auto flex max-w-xl flex-col items-center gap-4 px-4 py-24 text-center sm:px-6">
        <ShoppingBag className="h-8 w-8 text-stone-400" strokeWidth={1.2} />
        <p className="text-sm text-stone-500">Your bag is empty — nothing to check out.</p>
        <Link
          to="/shop/all"
          className="bg-[#1a1714] px-6 py-3 text-xs font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90"
        >
          Browse the shop
        </Link>
      </div>
    );
  }

  /* ------------------------------ Checkout ----------------------------- */
  return (
    <div className="rise mx-auto max-w-[1100px] px-4 py-12 sm:px-6 lg:px-10">
      <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">Checkout</h1>
      <div className="mt-8 grid grid-cols-1 gap-10 lg:grid-cols-[1.1fr_0.9fr]">
        {/* Details form */}
        <form onSubmit={submit} className="space-y-4">
          <p className="eyebrow text-stone-500">Shipping details</p>
          <Field label="Full name" value={name} onChange={setName} required placeholder="Jane Doe" />
          <Field
            label="Email"
            value={email}
            onChange={setEmail}
            type="email"
            required
            placeholder="jane@example.com"
          />
          <div>
            <label className="block text-xs font-medium text-stone-600">Shipping address</label>
            <textarea
              value={address}
              onChange={(e) => setAddress(e.target.value)}
              required
              rows={3}
              placeholder="Street, city, postal code, country"
              className="mt-1.5 w-full resize-none border bg-white px-3 py-2.5 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
            />
          </div>

          <div className="flex items-start gap-2 rounded-sm bg-[#f5f5f5] px-4 py-3 text-xs text-stone-500">
            <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#1a1714]" />
            Demonstration checkout — no payment is taken and no card details are collected.
          </div>

          {error && <p className="text-xs font-medium text-[#a4524a]">{error}</p>}

          <button
            type="submit"
            disabled={busy}
            className="w-full bg-[#1a1714] py-3.5 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:opacity-60"
          >
            {busy ? 'Placing order…' : `Place order — ${money(total)}`}
          </button>
        </form>

        {/* Summary */}
        <aside className="h-fit border bg-white p-5 hairline">
          <p className="eyebrow text-stone-500">Order summary</p>
          <ul className="mt-4 space-y-4">
            {resolved.map((l) => (
              <li key={`${l.productId}-${l.size}-${l.colorName}`} className="flex gap-3">
                <div className="h-16 w-14 shrink-0 overflow-hidden bg-[#e5e5e5]">
                  <ProductMedia product={l.product} colorName={l.colorName} />
                </div>
                <div className="flex flex-1 flex-col">
                  <p className="text-sm font-medium text-[#1a1714]">{l.product.name}</p>
                  <p className="text-xs text-stone-500">
                    {l.colorName} · Size {l.size} · ×{l.qty}
                  </p>
                  <span className="mt-auto text-sm tabular-nums text-[#1a1714]">{money(l.lineTotal)}</span>
                </div>
              </li>
            ))}
          </ul>
          <div className="mt-5 space-y-1.5 border-t pt-4 text-sm hairline">
            <Row k="Subtotal" v={money(subtotal)} />
            <Row k="Shipping" v={shipping === 0 ? 'Free' : money(shipping)} />
            <div className="flex items-center justify-between pt-1 text-base font-semibold text-[#1a1714]">
              <span>Total</span>
              <span className="tabular-nums">{money(total)}</span>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}

function Field({
  label,
  value,
  onChange,
  type = 'text',
  required,
  placeholder,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  type?: string;
  required?: boolean;
  placeholder?: string;
}) {
  return (
    <div>
      <label className="block text-xs font-medium text-stone-600">{label}</label>
      <input
        type={type}
        value={value}
        required={required}
        placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
        className="mt-1.5 w-full border bg-white px-3 py-2.5 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
      />
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex items-center justify-between text-stone-500">
      <span>{k}</span>
      <span className="tabular-nums text-[#1a1714]">{v}</span>
    </div>
  );
}
