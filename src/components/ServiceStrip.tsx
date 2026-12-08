import { Headphones, PackageCheck, RefreshCw, ShieldCheck } from 'lucide-react';

const SERVICES = [
  { icon: PackageCheck, title: 'Complimentary Shipping', sub: 'On all orders over $50' },
  { icon: RefreshCw, title: 'Easy Returns', sub: '14-day return policy' },
  { icon: ShieldCheck, title: 'Secure Payments', sub: 'Encrypted and protected' },
  { icon: Headphones, title: 'Personal Shopping', sub: 'Style advice, just for you' },
];

export function ServiceStrip() {
  return (
    <section className="border-y bg-[#f5f5f5] hairline">
      <div className="mx-auto grid max-w-[1440px] grid-cols-2 gap-6 px-4 py-9 sm:px-6 lg:grid-cols-4 lg:px-10">
        {SERVICES.map(({ icon: Icon, title, sub }) => (
          <div key={title} className="flex items-center gap-3">
            <Icon className="h-5 w-5 shrink-0 text-[#1a1714]" strokeWidth={1.4} />
            <div>
              <p className="text-[0.82rem] font-semibold text-[#1a1714]">{title}</p>
              <p className="text-[0.75rem] text-stone-500">{sub}</p>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
