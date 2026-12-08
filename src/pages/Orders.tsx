import { useEffect, useState } from 'react';
import { Package } from 'lucide-react';
import { useCustomer } from '../lib/customerAuth';
import { Link } from '../lib/router';
import { apiBase, customerAuthHeader } from '../lib/apiBase';
import { money } from '../lib/format';

interface OrderItem {
  productId: string;
  name: string;
  size: string;
  colorName: string;
  qty: number;
  priceUsd: number;
}
interface Order {
  id: string;
  items: OrderItem[];
  subtotal: number;
  shipping: number;
  total: number;
  status: string;
  createdAt: number;
}

export function CustomerOrders() {
  const { customer } = useCustomer();
  const [orders, setOrders] = useState<Order[] | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!customer) return;
    let active = true;
    fetch(`${apiBase()}/api/orders/mine`, { headers: customerAuthHeader() })
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then((d: { orders: Order[] }) => active && setOrders(d.orders))
      .catch(() => active && setError('Could not load your orders — is the backend running?'));
    return () => {
      active = false;
    };
  }, [customer]);

  /* Not signed in */
  if (!customer) {
    return (
      <div className="rise mx-auto flex max-w-xl flex-col items-center gap-4 px-4 py-24 text-center sm:px-6">
        <Package className="h-8 w-8 text-stone-400" strokeWidth={1.2} />
        <p className="text-sm text-stone-500">Sign in to see your order history.</p>
        <Link
          to="/signin"
          className="bg-[#1a1714] px-6 py-3 text-xs font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90"
        >
          Sign in
        </Link>
      </div>
    );
  }

  return (
    <div className="rise mx-auto max-w-[900px] px-4 py-12 sm:px-6 lg:px-10">
      <nav className="flex items-center gap-2 text-xs text-stone-400">
        <Link to="/" className="hover:text-[#1a1714]">Home</Link>
        <span>/</span>
        <span className="text-[#1a1714]">My orders</span>
      </nav>
      <div className="mt-5 border-b pb-6 hairline">
        <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">My orders</h1>
        <p className="mt-1 text-sm text-stone-500">Signed in as {customer.email}</p>
      </div>

      {error ? (
        <div className="mt-8 rounded-sm border border-dashed bg-[#f5f5f5] p-5 text-sm text-stone-500 hairline">
          {error}
        </div>
      ) : !orders ? (
        <div className="mt-8 h-32 animate-pulse rounded bg-[#f5f5f5]" />
      ) : orders.length === 0 ? (
        <div className="mt-8 flex flex-col items-center gap-4 rounded-sm border border-dashed bg-white py-20 text-center text-sm text-stone-500 hairline">
          <Package className="h-7 w-7 text-stone-400" strokeWidth={1.2} />
          No orders yet.
          <Link
            to="/shop/all"
            className="bg-[#1a1714] px-6 py-3 text-xs font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90"
          >
            Start shopping
          </Link>
        </div>
      ) : (
        <div className="mt-8 space-y-4">
          {orders.map((o) => (
            <article key={o.id} className="border bg-white p-5 hairline">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b pb-3 hairline">
                <div>
                  <p className="font-mono text-sm text-[#1a1714]">{o.id}</p>
                  <p className="text-xs text-stone-400">{new Date(o.createdAt).toLocaleDateString()}</p>
                </div>
                <div className="flex items-center gap-3">
                  <span className="rounded-sm bg-[#f1f1f1] px-2 py-0.5 text-[0.62rem] font-medium uppercase tracking-wider text-[#1a1714]">
                    {o.status}
                  </span>
                  <span className="text-sm font-semibold tabular-nums text-[#1a1714]">{money(o.total)}</span>
                </div>
              </div>
              <ul className="mt-3 space-y-1.5">
                {o.items.map((i) => (
                  <li key={`${i.productId}-${i.size}-${i.colorName}`} className="flex justify-between text-sm">
                    <span className="text-stone-600">
                      {i.name} · {i.colorName} · {i.size} · ×{i.qty}
                    </span>
                    <span className="tabular-nums text-[#1a1714]">{money(i.priceUsd * i.qty)}</span>
                  </li>
                ))}
              </ul>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
