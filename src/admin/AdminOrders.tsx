import { useEffect, useMemo, useState } from 'react';
import { Receipt } from 'lucide-react';
import { apiBase, authHeader } from '../lib/apiBase';
import { money } from '../lib/format';
import { DataSource } from './DataSource';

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
  customerName: string;
  email: string;
  address: string;
  items: OrderItem[];
  subtotal: number;
  shipping: number;
  total: number;
  status: string;
  createdAt: number;
}

export function AdminOrders() {
  const [orders, setOrders] = useState<Order[] | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    fetch(`${apiBase()}/api/orders`, { headers: authHeader() })
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then((d: { orders: Order[] }) => active && setOrders(d.orders))
      .catch(() => active && setError('Could not load orders — is the backend running?'));
    return () => {
      active = false;
    };
  }, []);

  const revenue = useMemo(
    () => (orders ? orders.reduce((s, o) => s + o.total, 0) : 0),
    [orders],
  );

  return (
    <div className="rise mx-auto max-w-[1200px]">
      <div>
        <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">Orders</h1>
        <p className="mt-1 text-sm text-stone-500">
          Every order placed through the store’s checkout. No payments are processed.
        </p>
        <DataSource className="mt-4" data="orders" method={{ count: 'orders, items and revenue added up' }} />
      </div>

      {error ? (
        <div className="mt-8 rounded-sm border border-dashed bg-[#f5f5f5] p-5 text-sm text-stone-500 hairline">
          {error}
        </div>
      ) : !orders ? (
        <div className="mt-8 h-40 animate-pulse rounded bg-[#f5f5f5]" />
      ) : orders.length === 0 ? (
        <div className="mt-8 flex flex-col items-center gap-3 rounded-sm border border-dashed bg-white py-20 text-center text-sm text-stone-500 hairline">
          <Receipt className="h-7 w-7 text-stone-400" strokeWidth={1.2} />
          No orders yet. Place one from the storefront checkout to see it here.
        </div>
      ) : (
        <>
          <div className="mt-6 flex flex-wrap gap-4">
            <Kpi label="Orders" value={String(orders.length)} />
            <Kpi
              label="Items sold"
              value={String(orders.reduce((s, o) => s + o.items.reduce((n, i) => n + i.qty, 0), 0))}
            />
            <Kpi label="Order revenue" value={money(revenue)} accent />
          </div>

          <div className="mt-6 overflow-hidden border bg-white hairline">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left text-xs uppercase tracking-wide text-stone-500 hairline">
                  <th className="px-4 py-3">Order</th>
                  <th className="px-4 py-3">Customer</th>
                  <th className="px-4 py-3">Items</th>
                  <th className="px-4 py-3 text-right">Total</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Date</th>
                </tr>
              </thead>
              <tbody>
                {orders.map((o) => (
                  <tr key={o.id} className="border-b align-top last:border-b-0 hairline">
                    <td className="px-4 py-3 font-mono text-xs text-[#1a1714]">{o.id}</td>
                    <td className="px-4 py-3">
                      <p className="text-[#1a1714]">{o.customerName}</p>
                      <p className="text-xs text-stone-400">{o.email}</p>
                    </td>
                    <td className="px-4 py-3 text-stone-600">
                      {o.items.map((i) => (
                        <div key={`${i.productId}-${i.size}-${i.colorName}`} className="text-xs">
                          {i.name} · {i.size} · ×{i.qty}
                        </div>
                      ))}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-[#1a1714]">{money(o.total)}</td>
                    <td className="px-4 py-3">
                      <span className="rounded-sm bg-[#f1f1f1] px-2 py-0.5 text-[0.62rem] font-medium uppercase tracking-wider text-[#1a1714]">
                        {o.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right text-xs text-stone-400">
                      {new Date(o.createdAt).toLocaleDateString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

function Kpi({ label, value, accent }: { label: string; value: string; accent?: boolean }) {
  return (
    <div className={`border p-3 hairline ${accent ? 'bg-[#1d1b18] text-[#ffffff]' : 'bg-[#ffffff]'}`}>
      <p className={`eyebrow ${accent ? 'text-stone-400' : 'text-stone-500'}`}>{label}</p>
      <p className={`mt-1 display text-2xl ${accent ? '' : 'text-[#1a1714]'}`}>{value}</p>
    </div>
  );
}
