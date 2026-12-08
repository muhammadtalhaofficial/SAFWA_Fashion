import { useEffect, useMemo, useState } from 'react';
import { getRecommendationsModel, type RecommendationsModel } from '../api/safwa';
import { compactNum } from '../lib/format';
import { DataSource } from './DataSource';

/** Recommender trained on the cleaned H&M purchases (ml/models/product_recommendations):
 *  MAP@12 of every method on the same test week, examples, bought-together pairs. */
export function RecommendationsPanel() {
  const [d, setD] = useState<RecommendationsModel | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [ex, setEx] = useState(0);

  useEffect(() => {
    let active = true;
    getRecommendationsModel().then((r) => {
      if (!active) return;
      setD(r);
      setLoaded(true);
    });
    return () => {
      active = false;
    };
  }, []);

  const rows = useMemo(() => (d ? Object.entries(d.results).sort((a, b) => b[1].map12 - a[1].map12) : []), [d]);

  if (!loaded) return <div className="mt-10 h-64 animate-pulse bg-[#f5f5f5]" />;
  if (!d) {
    return (
      <div className="mt-10 border border-dashed bg-[#f5f5f5] p-5 text-xs text-stone-500 hairline">
        <p className="text-sm font-semibold text-[#1a1714]">Product recommendations · not trained</p>
        Run <span className="font-mono">ml/models/product_recommendations/train.py</span>.
      </div>
    );
  }

  const maxMap = Math.max(...rows.map(([, r]) => r.map12), 1e-9);
  const served = d.results[d.served];
  const example = d.examples[ex];

  return (
    <section className="mt-10 border bg-white p-6 hairline sm:p-8">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">
            Product recommendations · MAP@12
          </p>
          <p className="mt-1 text-xs text-stone-500">
            12 articles per customer for the week {d.weeks.test[0]} to {d.weeks.test[1]}, scored against what{' '}
            {compactNum(d.test_customers)} H&amp;M customers actually bought. Trained on the week before.
          </p>
        </div>
        <span className="border px-2 py-0.5 text-[0.62rem] font-medium uppercase tracking-wide text-[#1a1714] hairline">
          Served: {d.served}
        </span>
      </div>
      <DataSource className="mt-4" data="hm" method={{ model: 'Gradient Boosting ranker over candidate articles' }} />

      <div className="mt-5 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="MAP@12" value={served.map12.toFixed(4)} note={`${d.lift_vs_best_baseline >= 0 ? '+' : ''}${(d.lift_vs_best_baseline * 100).toFixed(0)}% vs best sellers`} />
        <Stat label="Hit rate" value={`${(served.hit_rate * 100).toFixed(1)}%`} note="customers with 1+ right article in 12" />
        <Stat label="Recall@12" value={`${(served.recall12 * 100).toFixed(1)}%`} note="share of their purchases recommended" />
        <Stat label="Candidate recall" value={`${(d.candidate_recall * 100).toFixed(1)}%`} note="ceiling for any re-ranker" />
      </div>

      <div className="mt-6">
        <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">Every method on the same test week</p>
        <div className="mt-3 space-y-1.5">
          {rows.map(([name, r]) => (
            <div key={name} className="flex items-center gap-3 text-xs">
              <span className={`w-64 shrink-0 truncate ${name === d.served ? 'font-semibold text-[#1a1714]' : 'text-stone-600'}`} title={name}>
                {name}
              </span>
              <div className="h-3 flex-1 bg-[#f1f1f1]">
                <div className="h-3 bg-[#1a1714]" style={{ width: `${(r.map12 / maxMap) * 100}%` }} />
              </div>
              <span className="w-14 text-right tabular-nums text-stone-600">{r.map12.toFixed(4)}</span>
            </div>
          ))}
        </div>
        <p className="mt-2 text-[0.68rem] leading-relaxed text-stone-500">
          MAP@12 rewards correct articles near the top of the list. The served method was chosen on customers held out
          of the training week, before the test week was scored.
        </p>
      </div>

      {example && (
        <div className="mt-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">
              Example: {example.customer}
            </p>
            <div className="flex gap-1">
              {d.examples.map((_, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => setEx(i)}
                  className={`border px-2.5 py-1 text-xs hairline ${i === ex ? 'border-[#1a1714] bg-[#1a1714] text-white' : 'bg-white text-[#1a1714]'}`}
                >
                  {i + 1}
                </button>
              ))}
            </div>
          </div>
          <div className="mt-3 grid gap-5 lg:grid-cols-[1fr_2fr]">
            <div>
              <p className="text-[0.68rem] uppercase tracking-wide text-stone-400">Recently bought</p>
              <ul className="mt-2 space-y-1 text-xs text-[#1a1714]">
                {example.recent_purchases.map((a, i) => (
                  <li key={i}>
                    {a.name} <span className="text-stone-400">· {a.type}, {a.colour}</span>
                  </li>
                ))}
              </ul>
            </div>
            <div>
              <p className="text-[0.68rem] uppercase tracking-wide text-stone-400">
                Recommended for the test week (bold = they bought it)
              </p>
              <ol className="mt-2 grid grid-cols-1 gap-x-6 gap-y-1 text-xs sm:grid-cols-2">
                {example.recommended.map((a, i) => (
                  <li key={i} className={a.bought ? 'font-semibold text-[#1a1714]' : 'text-stone-600'}>
                    {i + 1}. {a.name} <span className="font-normal text-stone-400">· {a.type}, {a.colour}</span>
                    {a.bought && <span className="ml-1 text-[0.62rem] uppercase tracking-wide">bought</span>}
                  </li>
                ))}
              </ol>
            </div>
          </div>
        </div>
      )}

      {d.bought_together.length > 0 && (
        <div className="mt-8">
          <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">
            Bought together most often (same customer, same day, last 8 weeks)
          </p>
          <div className="mt-3 overflow-x-auto border hairline">
            <table className="w-full min-w-[560px] text-xs">
              <tbody>
                {d.bought_together.map((p, i) => (
                  <tr key={i} className="border-b last:border-b-0 hairline">
                    <td className="px-3 py-2 text-[#1a1714]">
                      {p.a.name} <span className="text-stone-400">· {p.a.type}, {p.a.colour}</span>
                    </td>
                    <td className="px-3 py-2 text-[#1a1714]">
                      {p.b.name} <span className="text-stone-400">· {p.b.type}, {p.b.colour}</span>
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums text-stone-600">{p.baskets} baskets</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="border bg-white p-4 hairline">
      <p className="eyebrow text-stone-500">{label}</p>
      <p className="display mt-2 text-3xl text-[#1a1714]">{value}</p>
      <p className="mt-1 text-[0.68rem] text-stone-500">{note}</p>
    </div>
  );
}
