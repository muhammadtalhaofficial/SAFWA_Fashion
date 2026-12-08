import { useEffect, useMemo, useState } from 'react';
import { getChurnModel, type ChurnModel } from '../api/safwa';
import { compactNum } from '../lib/format';
import { DataSource } from './DataSource';

const pct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`;

const METHOD_NAMES: Record<string, string> = {
  linear_regression: 'Linear Regression',
  logistic_regression: 'Logistic Regression',
  gradient_descent: 'Gradient Descent',
  svm: 'SVM',
  knn: 'KNN',
  decision_tree: 'Decision Tree',
  random_forest: 'Random Forest',
  gradient_boosting: 'Gradient Boosting',
  rfm_score: 'RFM score (baseline)',
  rule_bought_in_the_last_8_weeks: 'Rule: bought in last 8 weeks (baseline)',
};

const FEATURE_NAMES: Record<string, string> = {
  recency_days: 'days since last purchase',
  tenure_days: 'days since first purchase',
  visits: 'shopping days',
  units: 'units bought',
  spend: 'spend',
  avg_units_per_visit: 'units per shopping day',
  avg_price: 'average price',
  online_share: 'online share',
  visits_last_8w: 'shopping days, last 8 weeks',
  spend_last_8w: 'spend, last 8 weeks',
  visits_per_month: 'shopping days per month',
  recent_visit_share: 'share of visits in last 8 weeks',
  spend_per_visit: 'spend per shopping day',
  one_timer: 'bought on one day only',
  days_since_per_gap: 'days since last buy vs usual gap',
  age: 'age',
  age_missing: 'age was missing',
  club_active: 'club member active',
  fashion_news: 'fashion news subscriber',
  active_flag: 'active flag',
  club_member_status: 'club member status',
  fashion_news_frequency: 'fashion news frequency',
};

const methodName = (k: string) => METHOD_NAMES[k] ?? k.replace(/_/g, ' ');
const featureName = (k: string) => FEATURE_NAMES[k] ?? k.replace(/_/g, ' ');

/** H&M churn model from the 11-phase pipeline (ml/pipelines/churn_hm): every method on the test customers,
 *  what the served model relies on, and today's customers by risk with who to contact first. */
export function ChurnPanel() {
  const [d, setD] = useState<ChurnModel | null>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let active = true;
    getChurnModel().then((r) => {
      if (!active) return;
      setD(r);
      setLoaded(true);
    });
    return () => {
      active = false;
    };
  }, []);

  // Only the served model and the baselines it has to beat.
  const rows = useMemo(() => {
    if (!d) return [];
    const served = d.model.toLowerCase().replace(/ /g, '_');
    return Object.entries(d.comparison_test)
      .filter(([key]) => key === served || key.includes('rfm') || key.startsWith('rule'))
      .sort((a, b) => b[1].f1 - a[1].f1);
  }, [d]);
  const drivers = useMemo(() => (d ? Object.entries(d.feature_importance).slice(0, 6) : []), [d]);

  if (!loaded) return <div className="mt-10 h-64 animate-pulse bg-[#f5f5f5]" />;
  if (!d) {
    return (
      <div className="mt-10 border border-dashed bg-[#f5f5f5] p-5 text-xs text-stone-500 hairline">
        <p className="text-sm font-semibold text-[#1a1714]">Churn prediction · not trained</p>
        Run the 11 phases in <span className="font-mono">ml/pipelines/churn_hm/</span>.
      </div>
    );
  }

  const s = d.metrics_test;
  const b = d.metrics_baseline;
  const served = d.model.toLowerCase().replace(/ /g, '_');
  const maxF1 = Math.max(...rows.map(([, r]) => r.f1), 1e-9);
  const maxImp = Math.max(...drivers.map(([, v]) => v), 1e-9);

  return (
    <section className="mt-10 border bg-white p-6 hairline sm:p-8">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">
            Churn prediction · will they buy again in 30 days?
          </p>
          <p className="mt-1 text-xs text-stone-500">
            11-phase pipeline. Trained on customers as of {d.cutoff}; tested on {compactNum(d.test_customers)} held-out
            customers and on a later month ({d.metrics_later_month.cutoff}, {compactNum(d.metrics_later_month.customers)}{' '}
            customers).
          </p>
        </div>
        <span className="border px-2 py-0.5 text-[0.62rem] font-medium uppercase tracking-wide text-[#1a1714] hairline">
          Served: {d.model}
        </span>
      </div>
      <DataSource className="mt-4" data="hm" method={{ model: 'Random Forest' }} />

      <div className="mt-5 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="F1 (bought again)" value={s.f1.toFixed(3)} note={`best baseline ${b.f1.toFixed(3)}`} />
        <Stat label="ROC-AUC" value={s.roc_auc.toFixed(3)} note={`best baseline ${b.roc_auc.toFixed(3)}`} />
        <Stat label="Later month ROC-AUC" value={d.metrics_later_month.roc_auc.toFixed(3)} note="one month after training" />
        <Stat label="Valuable, high risk" value={compactNum(d.today.valuable_high_risk)} note="top-10% spenders, risk 80%+" />
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">Served model vs baselines on the test customers (F1)</p>
          <div className="mt-3 space-y-1.5">
            {rows.map(([key, r]) => (
              <div key={key} className="flex items-center gap-3 text-xs">
                <span
                  className={`w-56 shrink-0 truncate ${key === served ? 'font-semibold text-[#1a1714]' : 'text-stone-600'}`}
                  title={methodName(key)}
                >
                  {methodName(key)}
                </span>
                <div className="h-3 flex-1 bg-[#f1f1f1]">
                  <div
                    className={`h-3 ${key.includes('rfm') || key.startsWith('rule') ? 'bg-[#a3a3a3]' : 'bg-[#1a1714]'}`}
                    style={{ width: `${(r.f1 / maxF1) * 100}%` }}
                  />
                </div>
                <span className="w-12 text-right tabular-nums text-stone-600">{r.f1.toFixed(3)}</span>
              </div>
            ))}
          </div>
          <p className="mt-2 text-[0.68rem] text-stone-500">
            Grey bars are baselines. The model was chosen on validation F1, and the test set was scored once.
          </p>
        </div>
        <div>
          <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">What the model relies on</p>
          <div className="mt-3 space-y-1.5">
            {drivers.map(([name, v]) => (
              <div key={name} className="flex items-center gap-3 text-xs">
                <span className="w-56 shrink-0 truncate text-stone-600" title={featureName(name)}>
                  {featureName(name)}
                </span>
                <div className="h-3 flex-1 bg-[#f1f1f1]">
                  <div className="h-3 bg-[#1a1714]" style={{ width: `${(Math.max(v, 0) / maxImp) * 100}%` }} />
                </div>
                <span className="w-12 text-right tabular-nums text-stone-600">{v.toFixed(3)}</span>
              </div>
            ))}
          </div>
          <p className="mt-2 text-[0.68rem] text-stone-500">
            ROC-AUC lost when the feature is shuffled on the test customers (permutation importance).
          </p>
        </div>
      </div>

      <div className="mt-8 grid gap-6 lg:grid-cols-[1fr_1.6fr]">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">
            Customers today by churn risk ({compactNum(d.today.customers)}, {d.today.cutoff})
          </p>
          <table className="mt-3 w-full text-xs">
            <thead>
              <tr className="border-b text-left text-stone-500 hairline">
                <th className="py-2 font-medium">Risk</th>
                <th className="py-2 text-right font-medium">Customers</th>
                <th className="py-2 text-right font-medium">Past spend</th>
              </tr>
            </thead>
            <tbody>
              {d.today.risk_bands.map((r) => (
                <tr key={r.band} className="border-b last:border-b-0 hairline">
                  <td className="py-2 text-[#1a1714]">
                    {r.band} <span className="text-stone-400">({pct(r.risk_from, 0)} to {pct(r.risk_to, 0)})</span>
                  </td>
                  <td className="py-2 text-right tabular-nums">{compactNum(r.customers)} ({r.pct}%)</td>
                  <td className="py-2 text-right tabular-nums">{r.pct_spend}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div>
          <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">
            Contact first: valuable customers slipping away
          </p>
          <div className="mt-3 max-h-72 overflow-auto border hairline">
            <table className="w-full min-w-[520px] text-xs">
              <thead className="sticky top-0 bg-[#f5f5f5]">
                <tr className="text-left text-stone-500">
                  <th className="px-3 py-2 font-medium">Customer</th>
                  <th className="px-3 py-2 font-medium">Segment</th>
                  <th className="px-3 py-2 text-right font-medium">Days since buy</th>
                  <th className="px-3 py-2 text-right font-medium">Chance to return</th>
                </tr>
              </thead>
              <tbody>
                {d.today.contact_list.map((c) => (
                  <tr key={c.customer} className="border-t hairline">
                    <td className="px-3 py-2 text-[#1a1714]">{c.customer}</td>
                    <td className="px-3 py-2 text-stone-600">{c.segment}</td>
                    <td className="px-3 py-2 text-right tabular-nums">{c.days_since_last_purchase}</td>
                    <td className="px-3 py-2 text-right tabular-nums">{pct(c.return_chance)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-[0.68rem] text-stone-500">{d.today.valuable_definition}, sorted by lowest chance to return.</p>
        </div>
      </div>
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
