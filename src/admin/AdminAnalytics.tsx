import { useEffect, useMemo, useState } from 'react';
import { BrainCircuit, MessageSquareText, PieChart, Users, MapPin } from 'lucide-react';
import {
  getGeography,
  getReviewsSummary,
  getSales,
  getCustomerSegments,
  getSentiment,
  predictSentiment,
  type GeographyResult,
  type LiveReview,
  type ReviewBreakdown,
  type ReviewsSummary,
  type SalesResult,
  type CustomerSegmentsResult,
  type SentimentPrediction,
  type SentimentSummary,
} from '../api/safwa';
import { compactNum } from '../lib/format';
import { getProduct } from '../data/products';
import { RecommendationsPanel } from './RecommendationsPanel';
import { ChurnPanel } from './ChurnPanel';
import { DataSource } from './DataSource';

const SENT_COLOR: Record<string, string> = { negative: '#a3a3a3', neutral: '#737373', positive: '#1a1714' };

export function AdminAnalytics() {
  const [sentiment, setSentiment] = useState<SentimentSummary | null>(null);
  const [segments, setSegments] = useState<CustomerSegmentsResult | null>(null);
  const [sales, setSales] = useState<SalesResult | null>(null);
  const [geography, setGeography] = useState<GeographyResult | null>(null);
  const [reviews, setReviews] = useState<ReviewsSummary | null>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let active = true;
    Promise.all([getSentiment(), getCustomerSegments(), getSales(), getGeography(), getReviewsSummary()]).then(
      ([se, sg, sa, ge, rv]) => {
        if (!active) return;
        setSentiment(se);
        setSegments(sg);
        setSales(sa);
        setGeography(ge);
        setReviews(rv);
        setLoaded(true);
      },
    );
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="rise mx-auto max-w-[1200px]">
      <div>
        <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">ML Analytics</h1>
        <p className="mt-1 text-sm text-stone-500">
          What the models learned about customers and products. Each panel shows its data and its model:
          review sentiment, H&amp;M sales, customer groups, who may stop buying, product recommendations and where
          customers come from.
        </p>
      </div>

      <SentimentPanel data={sentiment} loaded={loaded} />
      <LiveReviewsPanel data={reviews} loaded={loaded} />
      <SalesPanel data={sales} loaded={loaded} />
      <SegmentsPanel data={segments} loaded={loaded} />
      <ChurnPanel />
      <RecommendationsPanel />
      <GeographyPanel data={geography} loaded={loaded} />
    </div>
  );
}

/* ----------------------------- Sentiment ----------------------------- */
function SentimentPanel({ data, loaded }: { data: SentimentSummary | null; loaded: boolean }) {
  const [text, setText] = useState('The dress ran small and the fabric felt cheap.');
  const [pred, setPred] = useState<SentimentPrediction | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true);
    setPred(await predictSentiment(text));
    setBusy(false);
  };

  return (
    <Section
      icon={MessageSquareText}
      title="Feedback sentiment"
      source={
        <DataSource
          data="rtrReviews"
          method={{ model: 'Multinomial Naive Bayes · words, two-word phrases and negation' }}
          note="Labels come from the rating: 8–10 positive, 6 neutral, 4 or less negative. “Don’t like” is read as the opposite of “like”."
        />
      }
    >
      {!loaded ? (
        <Skeleton />
      ) : !data ? (
        <Unavailable what="sentiment model" cmd="ml/models/review_sentiment/train.py" />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.1fr_1fr]">
          <div>
            <div className="flex flex-wrap gap-4">
              <Kpi label="Reviews analysed" value={compactNum(data.reviews)} />
              <Kpi label="Macro F1 · test" value={data.metrics.macro_f1.toFixed(3)} />
              <Kpi label="Negative reviews" value={compactNum(data.negative_reviews)} />
            </div>

            <ModelVsBaseline data={data} />

            {/* Distribution */}
            <p className="mt-5 text-xs font-semibold uppercase tracking-wide text-stone-500">Sentiment mix</p>
            <div className="mt-2 flex h-5 overflow-hidden rounded-sm">
              {(['positive', 'neutral', 'negative'] as const).map((c) => (
                <div
                  key={c}
                  style={{ width: `${data.distribution[c]}%`, backgroundColor: SENT_COLOR[c] }}
                  title={`${c} ${data.distribution[c]}%`}
                />
              ))}
            </div>
            <div className="mt-2 flex gap-4 text-xs text-stone-500">
              {(['positive', 'neutral', 'negative'] as const).map((c) => (
                <span key={c} className="flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full" style={{ backgroundColor: SENT_COLOR[c] }} />
                  {c} {data.distribution[c]}%
                </span>
              ))}
            </div>

            {/* Top issues */}
            <p className="mt-6 text-xs font-semibold uppercase tracking-wide text-stone-500">
              Top issues in negative reviews
            </p>
            <div className="mt-2 space-y-1.5">
              {data.top_issues.map((it) => (
                <div key={it.theme} className="flex items-center gap-3">
                  <span className="w-36 shrink-0 text-sm text-[#1a1714]">{it.theme}</span>
                  <div className="h-4 flex-1 overflow-hidden rounded-sm bg-[#f5f5f5]">
                    <div className="h-full rounded-sm bg-[#1a1714]" style={{ width: `${Math.min(100, it.pct_of_negative)}%` }} />
                  </div>
                  <span className="w-28 text-right text-xs tabular-nums text-stone-500">
                    {compactNum(it.reviews)} · {it.pct_of_negative}%
                  </span>
                </div>
              ))}
            </div>
            <p className="mt-3 text-[0.68rem] text-stone-400">{data.note}</p>
          </div>

          {/* Try it */}
          <div className="border bg-[#f5f5f5] p-4 hairline">
            <p className="flex items-center gap-2 text-sm font-semibold text-[#1a1714]">
              <BrainCircuit className="h-4 w-4 text-[#1a1714]" /> Classify feedback
            </p>
            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              rows={3}
              className="mt-3 w-full resize-none border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
            />
            <button
              type="button"
              onClick={run}
              disabled={busy}
              className="mt-3 flex w-full items-center justify-center gap-2 bg-[#1a1714] py-2.5 text-xs font-medium uppercase tracking-[0.12em] text-[#ffffff] hover:opacity-90 disabled:opacity-60"
            >
              {busy ? 'Classifying…' : 'Classify'}
            </button>
            {pred && (
              <div className="mt-4">
                <p className="text-sm">
                  Predicted: <span className="font-semibold capitalize" style={{ color: SENT_COLOR[pred.label] }}>{pred.label}</span>
                </p>
                <div className="mt-2 space-y-1.5">
                  {(['negative', 'neutral', 'positive'] as const).map((c) => (
                    <div key={c} className="flex items-center gap-2">
                      <span className="w-16 text-xs capitalize text-stone-600">{c}</span>
                      <div className="h-2 flex-1 overflow-hidden rounded-full bg-white">
                        <div className="h-full rounded-full" style={{ width: `${Math.round(pred.probabilities[c] * 100)}%`, backgroundColor: SENT_COLOR[c] }} />
                      </div>
                      <span className="w-9 text-right text-xs tabular-nums">{Math.round(pred.probabilities[c] * 100)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </Section>
  );
}

/** The served sentiment model next to the previous version and the always-positive baseline. */
function ModelVsBaseline({ data }: { data: SentimentSummary }) {
  const c = data.comparison;
  if (!c) return null;
  const baseline = c["Always 'positive' (baseline)"];
  const previous = c['Naive Bayes · single words (previous)'];
  const rows: [string, number, number][] = [
    ['This model', data.metrics.macro_f1, data.metrics.macro_f1_titles ?? NaN],
    ...(previous ? [['Previous (single words)', previous.test_macro_f1_reviews, previous.test_macro_f1_titles] as [string, number, number]] : []),
    ...(baseline ? [['Always “positive”', baseline.test_macro_f1_reviews, baseline.test_macro_f1_titles] as [string, number, number]] : []),
  ];
  return (
    <div className="mt-4 overflow-x-auto">
      <table className="w-full text-xs">
        <thead>
          <tr className="text-left text-stone-500">
            <th className="py-1 pr-3 font-medium">Test macro F1</th>
            <th className="py-1 pr-3 text-right font-medium">Full reviews</th>
            <th className="py-1 text-right font-medium">One-line titles</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, full, short], i) => (
            <tr key={name} className="border-t hairline">
              <td className={`py-1 pr-3 ${i === 0 ? 'font-semibold text-[#1a1714]' : 'text-stone-600'}`}>{name}</td>
              <td className="py-1 pr-3 text-right tabular-nums">{full.toFixed(3)}</td>
              <td className="py-1 text-right tabular-nums">{Number.isFinite(short) ? short.toFixed(3) : '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-1 text-[0.68rem] text-stone-400">
        Macro F1 weighs the three classes equally; accuracy would hide that 92% of reviews are positive. Store
        reviews are short, so the model is also tested on the reviews’ one-line titles.
      </p>
    </div>
  );
}

/* -------------------------- Live store reviews -------------------------- */
type ReviewFilter = 'all' | 'negative' | 'mismatch';

const ABOUT_LABEL = { product: 'About products', store: 'About shopping with SAFWA' } as const;

function LiveReviewsPanel({ data, loaded }: { data: ReviewsSummary | null; loaded: boolean }) {
  const [filter, setFilter] = useState<ReviewFilter>('all');
  const list = useMemo(() => {
    if (!data) return [];
    if (filter === 'negative') return data.recent_negative;
    if (filter === 'mismatch') return data.recent.filter((r) => r.ratingMismatch);
    return data.recent;
  }, [data, filter]);

  return (
    <Section
      icon={MessageSquareText}
      title="Live store reviews"
      source={
        <DataSource
          data="storeReviews"
          method={{ model: 'Multinomial Naive Bayes on the words · the stars when the words are neutral' }}
          note={
            'Each review is labelled from its words by the sentiment model above. When the words have no clear ' +
            'lean (neutral), the shopper’s own stars decide: 4–5 positive, 3 neutral, 1–2 negative. Reviews whose ' +
            'stars and words point opposite ways are flagged.'
          }
        />
      }
    >
      {!loaded ? (
        <Skeleton />
      ) : !data || data.total === 0 ? (
        <div className="rounded-sm border border-dashed bg-[#f5f5f5] p-5 text-sm text-stone-500 hairline">
          No store reviews yet. Shoppers write them on product pages, either about the product or about shopping
          with SAFWA; each is labelled by the sentiment model and counted here.
        </div>
      ) : (
        <div className="space-y-6">
          <div className="flex flex-wrap gap-4">
            <Kpi label="Reviews collected" value={compactNum(data.total)} />
            <Kpi label="Avg rating" value={`${data.avg_rating} of 5`} />
            <Kpi label="Negative" value={`${data.distribution.negative}%`} accent />
            <Kpi label="Stars and words disagree" value={compactNum(data.mismatches)} />
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {(['product', 'store'] as const).map((a) => (
              <AboutCard key={a} title={ABOUT_LABEL[a]} b={data.by_about[a]} />
            ))}
          </div>

          <div>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">Latest reviews</p>
              <div className="flex gap-1.5" role="group" aria-label="Filter reviews">
                {(
                  [
                    ['all', 'All'],
                    ['negative', 'Negative'],
                    ['mismatch', 'Stars ≠ words'],
                  ] as const
                ).map(([k, label]) => (
                  <button
                    key={k}
                    type="button"
                    aria-pressed={filter === k}
                    onClick={() => setFilter(k)}
                    className={`border px-2.5 py-1 text-xs transition-colors hairline ${
                      filter === k ? 'border-[#1a1714] bg-[#1a1714] text-[#ffffff]' : 'bg-white text-[#1a1714] hover:border-[#1a1714]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            <div className="mt-2 grid grid-cols-1 gap-2 md:grid-cols-2">
              {list.length === 0 ? (
                <p className="text-sm text-stone-400">No reviews here.</p>
              ) : (
                list.map((r) => <LiveReviewCard key={r.id} r={r} />)
              )}
            </div>
          </div>
        </div>
      )}
    </Section>
  );
}

function AboutCard({ title, b }: { title: string; b: ReviewBreakdown }) {
  return (
    <div className="border bg-white p-4 hairline">
      <div className="flex items-baseline justify-between gap-3">
        <p className="text-sm font-semibold text-[#1a1714]">{title}</p>
        <p className="text-xs text-stone-500">
          {b.total} review{b.total === 1 ? '' : 's'}
          {b.total > 0 && <> · {b.avg_rating} of 5</>}
        </p>
      </div>
      {b.total === 0 ? (
        <p className="mt-3 text-xs text-stone-400">None yet.</p>
      ) : (
        <>
          <div className="mt-3 flex h-3 overflow-hidden rounded-sm bg-[#f5f5f5]">
            {(['positive', 'neutral', 'negative'] as const).map((c) => (
              <div
                key={c}
                style={{ width: `${b.distribution[c]}%`, backgroundColor: SENT_COLOR[c] }}
                title={`${c} ${b.distribution[c]}% (${b.counts[c]})`}
              />
            ))}
          </div>
          <div className="mt-2 flex gap-4 text-xs text-stone-500">
            {(['positive', 'neutral', 'negative'] as const).map((c) => (
              <span key={c} className="flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: SENT_COLOR[c] }} />
                {c} {b.counts[c]}
              </span>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

function LiveReviewCard({ r }: { r: LiveReview }) {
  const product = getProduct(r.productId);
  return (
    <div className="border bg-white p-3 hairline">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs font-medium text-[#1a1714]">
          {r.author} · {r.rating} of 5
        </p>
        {r.sentiment && (
          <span
            className="border px-1.5 py-px text-[0.62rem] font-semibold uppercase tracking-wider hairline"
            style={{ color: SENT_COLOR[r.sentiment] === '#a3a3a3' ? '#525252' : SENT_COLOR[r.sentiment] }}
          >
            {r.sentiment}
            {r.sentimentFrom === 'stars' && <span className="font-normal normal-case tracking-normal"> · from stars</span>}
          </span>
        )}
      </div>
      <p className="mt-1 text-[0.7rem] text-stone-500">
        {r.about === 'store' ? 'About shopping with SAFWA' : product ? `About ${product.name}` : 'About a product no longer in the store'}
        {r.about === 'store' && product && <span className="text-stone-400"> · written on {product.name}</span>}
      </p>
      <p className="mt-1.5 line-clamp-2 text-sm text-stone-600">{r.text}</p>
      {r.ratingMismatch && (
        <p className="mt-1.5 text-[0.7rem] font-medium text-[#1a1714]">
          {r.rating} of 5 stars, but the words read {r.textSentiment}
        </p>
      )}
    </div>
  );
}

/* ------------------------------- Sales ------------------------------- */
function SalesPanel({ data, loaded }: { data: SalesResult | null; loaded: boolean }) {
  const maxUnits = useMemo(() => (data ? Math.max(...data.monthly.map((m) => m.units), 1) : 1), [data]);
  return (
    <Section
      icon={PieChart}
      title="Sales — monthly, best month & movers"
      source={<DataSource data="hm" method={{ count: 'units and revenue counted per article and month' }} />}
    >
      {!loaded ? (
        <Skeleton />
      ) : !data ? (
        <Unavailable what="sales aggregate (streaming the 3.5 GB transactions)" cmd="ml/analytics/sales_summary/aggregate.py" />
      ) : (
        <div className="space-y-6">
          <div className="flex flex-wrap gap-4">
            <Kpi label="Transactions" value={compactNum(data.total_transactions)} />
            <Kpi label="Articles sold" value={compactNum(data.distinct_articles_sold)} />
            {data.best_month && (
              <Kpi label={`Sale of the month · ${data.best_month.month}`} value={compactNum(data.best_month.units) + ' units'} accent />
            )}
          </div>

          {/* Monthly bars */}
          <div>
            <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">Monthly units</p>
            <div className="mt-2 flex items-end gap-1" style={{ height: 120 }}>
              {data.monthly.map((m) => (
                <div
                  key={m.month}
                  title={`${m.month}: ${m.units.toLocaleString()} units`}
                  className="flex-1 rounded-t-sm bg-[#1a1714]"
                  style={{ height: `${(m.units / maxUnits) * 100}%` }}
                />
              ))}
            </div>
            <div className="mt-1 flex justify-between text-[0.6rem] text-stone-400">
              <span>{data.monthly[0]?.month}</span>
              <span>{data.monthly[data.monthly.length - 1]?.month}</span>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <SellerTable title="Top sellers" rows={data.top_sellers} accent="#1a1714" />
            <SellerTable title="Least sold" rows={data.least_sellers} accent="#a3a3a3" />
          </div>
        </div>
      )}
    </Section>
  );
}

function SellerTable({ title, rows, accent }: { title: string; rows: SalesResult['top_sellers']; accent: string }) {
  return (
    <div>
      <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">{title}</p>
      <div className="mt-2 overflow-hidden border bg-white hairline">
        {rows.map((s, i) => (
          <div key={s.article_id} className="flex items-center gap-3 border-b px-3 py-2 last:border-b-0 hairline">
            <span className="w-5 text-xs tabular-nums text-stone-400">{i + 1}</span>
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm text-[#1a1714]">{s.name}</p>
              <p className="truncate text-[0.66rem] text-stone-400">{s.type}</p>
            </div>
            <span className="text-xs font-semibold tabular-nums" style={{ color: accent }}>
              {compactNum(s.units)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ----------------------------- Segments ----------------------------- */
function SegmentsPanel({ data, loaded }: { data: CustomerSegmentsResult | null; loaded: boolean }) {
  const maxRate = data ? Math.max(...data.segments.map((s) => s.bought_next_4w_pct), 1) : 1;
  return (
    <Section
      icon={Users}
      title={`Customer segments · RFM K-Means (k = ${data?.k ?? '…'})`}
      subtitle={data ? `${compactNum(data.customers)} customers · purchases before ${data.cutoff}` : undefined}
      source={<DataSource data="hm" method={{ model: 'K-Means on recency, frequency and spend (RFM)' }} />}
    >
      {!loaded ? (
        <Skeleton />
      ) : !data ? (
        <Unavailable what="RFM segments" cmd="ml/models/customer_rfm_segments/train.py" />
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {data.segments.map((s) => (
              <div key={s.id} className="flex flex-col border bg-white p-4 hairline">
                <p className="text-xs text-stone-500">Segment {s.id}</p>
                <p className="mt-0.5 text-sm font-semibold leading-snug text-[#1a1714]">{s.name}</p>
                <p className="display mt-2 text-3xl text-[#1a1714]">{s.pct_revenue}%</p>
                <p className="text-xs text-stone-500">
                  of revenue from {s.pct_customers}% of customers ({compactNum(s.customers)})
                </p>
                <dl className="mt-3 space-y-1 text-xs text-stone-600">
                  <Row k="Days since last buy" v={`${Math.round(s.median_recency_days)}`} />
                  <Row k="Shopping days" v={`${Math.round(s.median_visits)}`} />
                  <Row k="Median age" v={`${Math.round(s.median_age)}`} />
                  <Row k="Channel" v={s.channel} />
                </dl>
                <p className="mt-3 border-t pt-3 text-xs leading-relaxed text-[#1a1714] hairline">{s.action}</p>
              </div>
            ))}
          </div>

          <div>
            <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">
              Bought again in the held-out weeks ({data.held_out_weeks[0]} to {data.held_out_weeks[1]})
            </p>
            <div className="mt-3 space-y-1.5">
              {data.segments.map((s) => (
                <div key={s.id} className="flex items-center gap-3 text-xs">
                  <span className="w-48 shrink-0 truncate text-[#1a1714]" title={s.name}>
                    {s.id}. {s.name}
                  </span>
                  <div className="h-3 flex-1 bg-[#f1f1f1]">
                    <div className="h-3 bg-[#1a1714]" style={{ width: `${(s.bought_next_4w_pct / maxRate) * 100}%` }} />
                  </div>
                  <span className="w-12 text-right tabular-nums text-stone-600">{s.bought_next_4w_pct}%</span>
                </div>
              ))}
            </div>
            <p className="mt-3 text-[0.68rem] leading-relaxed text-stone-500">
              Overall {data.validation.bought_next_4w_overall_pct}% bought again. The segments explain{' '}
              {(data.validation.eta_squared_kmeans * 100).toFixed(1)}% of the variance in who bought again, against{' '}
              {(data.validation.eta_squared_rfm_scores * 100).toFixed(1)}% for classic rule-based RFM scores. The
              held-out weeks were never used to build the segments. k chosen by silhouette and stability (
              {data.k_rule}).
            </p>
          </div>
        </div>
      )}
    </Section>
  );
}

function GeographyPanel({ data, loaded }: { data: GeographyResult | null; loaded: boolean }) {
  const maxCust = useMemo(
    () => (data ? Math.max(...data.top_by_customers.map((r) => r.customers), 1) : 1),
    [data],
  );
  return (
    <Section
      icon={MapPin}
      title="Where customers come from"
      source={<DataSource data="retail" method={{ count: 'customers and revenue counted per country' }} />}
    >
      {!loaded ? (
        <Skeleton />
      ) : !data ? (
        <Unavailable
          what="country aggregate (streaming the Online Retail II workbook)"
          cmd="ml/analytics/sales_by_country/aggregate.py"
        />
      ) : (
        <div className="space-y-6">
          <div className="flex flex-wrap gap-4">
            <Kpi label="Countries" value={String(data.countries)} />
            <Kpi label="Identified customers" value={compactNum(data.total_customers)} />
            <Kpi label="Total revenue" value={`£${compactNum(data.total_revenue)}`} accent />
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.15fr_1fr]">
            {/* Customers by country — ranked bars */}
            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">
                Customers by country
              </p>
              <div className="mt-3 space-y-1.5">
                {data.top_by_customers.map((r) => (
                  <div key={r.country} className="flex items-center gap-3">
                    <span className="w-28 shrink-0 truncate text-sm text-[#1a1714]">{r.country}</span>
                    <div className="h-4 flex-1 overflow-hidden rounded-sm bg-[#f5f5f5]">
                      <div
                        className="h-full rounded-sm bg-[#1a1714]"
                        style={{ width: `${Math.max(2, (r.customers / maxCust) * 100)}%` }}
                      />
                    </div>
                    <span className="w-24 text-right text-xs tabular-nums text-stone-500">
                      {compactNum(r.customers)} · {r.customer_pct}%
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {/* Revenue by country — table */}
            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">
                Revenue by country
              </p>
              <div className="mt-3 overflow-hidden border bg-white hairline">
                {data.top_by_revenue.slice(0, 8).map((r, i) => (
                  <div
                    key={r.country}
                    className="flex items-center gap-3 border-b px-3 py-2 last:border-b-0 hairline"
                  >
                    <span className="w-5 text-xs tabular-nums text-stone-400">{i + 1}</span>
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm text-[#1a1714]">{r.country}</p>
                      <p className="truncate text-[0.66rem] text-stone-400">
                        {compactNum(r.invoices)} orders
                      </p>
                    </div>
                    <span className="text-xs font-semibold tabular-nums text-[#1a1714]">
                      £{compactNum(r.revenue)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
          <p className="text-[0.68rem] text-stone-400">{data.method}</p>
        </div>
      )}
    </Section>
  );
}

/* ------------------------------ Shared ------------------------------ */
function Section({
  icon: Icon,
  title,
  subtitle,
  source,
  children,
}: {
  icon: typeof Users;
  title: string;
  subtitle?: string;
  /** The panel's data / model strip. */
  source?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="mt-8 border bg-white p-6 hairline sm:p-7">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
        <p className="flex items-center gap-2 text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">
          <Icon className="h-4 w-4 text-[#1a1714]" /> {title}
        </p>
        {subtitle && <span className="text-xs text-stone-400">{subtitle}</span>}
      </div>
      {source && <div className="-mt-2 mb-5">{source}</div>}
      {children}
    </section>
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

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex items-center justify-between">
      <dt>{k}</dt>
      <dd className="tabular-nums text-[#1a1714]">{v}</dd>
    </div>
  );
}

function Skeleton() {
  return <div className="h-40 animate-pulse rounded bg-[#f5f5f5]" />;
}

function Unavailable({ what, cmd }: { what: string; cmd: string }) {
  return (
    <div className="rounded-sm border border-dashed bg-[#f5f5f5] p-5 text-sm text-stone-500 hairline">
      The {what} isn’t available yet. Run <span className="font-mono text-xs">{cmd}</span> and reload.
    </div>
  );
}
