import { useEffect, useMemo, useState } from 'react';
import { BrainCircuit, Star } from 'lucide-react';
import type { Product } from '../data/products';
import { predictSentiment } from '../api/safwa';
import {
  addReview,
  getReviews,
  REVIEWS_EVENT,
  sentimentFor,
  syncReviewsFromServer,
  type Review,
  type ReviewAbout,
  type Sentiment,
} from '../lib/reviews';

const ABOUT_OPTIONS: { value: ReviewAbout; label: string; hint: string }[] = [
  { value: 'product', label: 'This product', hint: 'fit, fabric, quality' },
  { value: 'store', label: 'Shopping with SAFWA', hint: 'delivery, packaging, service' },
];

const SENT_META: Record<Sentiment, { label: string; color: string; soft: string }> = {
  positive: { label: 'Positive', color: '#1a1714', soft: '#f1f1f1' },
  neutral: { label: 'Neutral', color: '#737373', soft: '#f5f5f5' },
  negative: { label: 'Negative', color: '#525252', soft: '#f1f1f1' },
};

export function ProductReviews({ product }: { product: Product }) {
  const [reviews, setReviews] = useState<Review[]>(() => getReviews(product.id));
  const [rating, setRating] = useState(5);
  const [hover, setHover] = useState(0);
  const [author, setAuthor] = useState('');
  const [text, setText] = useState('');
  const [about, setAbout] = useState<ReviewAbout>('product');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const refresh = () => setReviews(getReviews(product.id));
    refresh();
    void syncReviewsFromServer(product.id); // pull any reviews from other visitors
    window.addEventListener(REVIEWS_EVENT, refresh);
    window.addEventListener('storage', refresh);
    return () => {
      window.removeEventListener(REVIEWS_EVENT, refresh);
      window.removeEventListener('storage', refresh);
    };
  }, [product.id]);

  // The product's rating counts only reviews about the product, not about shopping with SAFWA.
  const productReviews = useMemo(() => reviews.filter((r) => r.about !== 'store'), [reviews]);
  const avg = useMemo(() => {
    if (productReviews.length === 0) return product.rating;
    return productReviews.reduce((s, r) => s + r.rating, 0) / productReviews.length;
  }, [productReviews, product.rating]);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    const body = text.trim();
    if (!body) return;
    setBusy(true);
    // Classify the review live with the trained Naive-Bayes sentiment model (the server
    // labels it again with the same rule when it is saved).
    const pred = await predictSentiment(body);
    addReview({
      productId: product.id,
      author: author.trim() || 'Anonymous',
      rating,
      text: body,
      about,
      textSentiment: pred?.label,
      ...sentimentFor(pred?.label, rating),
    });
    setText('');
    setAuthor('');
    setRating(5);
    setAbout('product');
    setBusy(false);
  };

  return (
    <section className="mt-16 border-t pt-12 hairline">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="eyebrow text-[#1a1714]">Customer reviews</p>
          <h2 className="display mt-2 text-3xl text-[#1a1714] sm:text-4xl">What shoppers say</h2>
        </div>
        <div className="flex items-center gap-2 text-sm text-stone-500">
          <Stars value={Math.round(avg)} />
          <span className="tabular-nums text-[#1a1714]">{avg.toFixed(1)}</span>
          <span>· {productReviews.length || product.reviewCount} reviews</span>
        </div>
      </div>

      <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-[1fr_1.2fr]">
        {/* Write a review */}
        <form onSubmit={submit} className="h-fit border bg-[#f5f5f5] p-5 hairline">
          <p className="flex items-center gap-2 text-sm font-semibold text-[#1a1714]">
            <BrainCircuit className="h-4 w-4 text-[#1a1714]" /> Write a review
          </p>
          <p className="mt-1 text-xs text-stone-500">
            Your review is scored live by the trained Naive-Bayes sentiment model.
          </p>

          <fieldset className="mt-4">
            <legend className="text-xs font-medium text-stone-600">What is your review about?</legend>
            <div className="mt-2 grid grid-cols-2 gap-2">
              {ABOUT_OPTIONS.map((o) => (
                <label
                  key={o.value}
                  className={`cursor-pointer border px-3 py-2 text-left transition-colors hairline focus-within:ring-1 focus-within:ring-[#1a1714] ${
                    about === o.value ? 'border-[#1a1714] bg-white' : 'bg-white/60 hover:border-[#1a1714]'
                  }`}
                >
                  <input
                    type="radio"
                    name={`review-about-${product.id}`}
                    value={o.value}
                    checked={about === o.value}
                    onChange={() => setAbout(o.value)}
                    className="sr-only"
                  />
                  <span className="block text-sm font-medium text-[#1a1714]">{o.label}</span>
                  <span className="block text-[0.7rem] text-stone-500">{o.hint}</span>
                </label>
              ))}
            </div>
          </fieldset>

          <div className="mt-4 flex items-center gap-1" onMouseLeave={() => setHover(0)}>
            {[1, 2, 3, 4, 5].map((n) => (
              <button
                key={n}
                type="button"
                aria-label={`${n} star${n > 1 ? 's' : ''}`}
                onMouseEnter={() => setHover(n)}
                onClick={() => setRating(n)}
                className="p-0.5"
              >
                <Star
                  className={`h-6 w-6 ${
                    n <= (hover || rating) ? 'fill-[#1a1714] text-[#1a1714]' : 'text-stone-300'
                  }`}
                />
              </button>
            ))}
          </div>

          <input
            type="text"
            value={author}
            onChange={(e) => setAuthor(e.target.value)}
            placeholder="Your name (optional)"
            className="mt-4 w-full border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
          />
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={4}
            placeholder={
              about === 'store'
                ? 'How was shopping with SAFWA? Delivery, packaging, service…'
                : `How did ${product.name} fit and feel?`
            }
            className="mt-3 w-full resize-none border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
          />
          <button
            type="submit"
            disabled={busy || !text.trim()}
            className="mt-3 w-full bg-[#1a1714] py-3 text-xs font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:opacity-50"
          >
            {busy ? 'Scoring sentiment…' : 'Post review'}
          </button>
        </form>

        {/* Review list */}
        <div className="space-y-4">
          {reviews.length === 0 ? (
            <div className="flex h-full min-h-[8rem] items-center justify-center rounded-sm border border-dashed bg-white p-6 text-center text-sm text-stone-500 hairline">
              No reviews yet — be the first, and watch the model label your sentiment.
            </div>
          ) : (
            reviews.map((r) => {
              const meta = r.sentiment ? SENT_META[r.sentiment] : null;
              return (
                <article key={r.id} className="border bg-white p-4 hairline">
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-3">
                      <Stars value={r.rating} />
                      <span className="text-sm font-medium text-[#1a1714]">{r.author}</span>
                      {r.about === 'store' && (
                        <span className="border px-1.5 py-px text-[0.6rem] font-medium uppercase tracking-wider text-stone-500 hairline">
                          About shopping with SAFWA
                        </span>
                      )}
                    </div>
                    {meta && (
                      <span
                        className="flex items-center gap-1.5 rounded-sm px-2 py-0.5 text-[0.62rem] font-medium uppercase tracking-wider"
                        style={{ backgroundColor: meta.soft, color: meta.color }}
                        title={
                          r.sentimentFrom === 'stars'
                            ? 'The text had no clear lean, so the star rating decides'
                            : 'Predicted from the text by the trained Naive-Bayes sentiment model'
                        }
                      >
                        <BrainCircuit className="h-3 w-3" /> {meta.label}
                      </span>
                    )}
                  </div>
                  <p className="mt-2 text-sm leading-relaxed text-stone-600">{r.text}</p>
                  <p className="mt-2 text-[0.66rem] text-stone-400">
                    {new Date(r.createdAt).toLocaleDateString()}
                  </p>
                </article>
              );
            })
          )}
        </div>
      </div>
    </section>
  );
}

function Stars({ value }: { value: number }) {
  return (
    <span className="flex items-center gap-0.5" aria-label={`${value} out of 5`}>
      {Array.from({ length: 5 }).map((_, i) => (
        <Star
          key={i}
          className={`h-3.5 w-3.5 ${i < value ? 'fill-[#1a1714] text-[#1a1714]' : 'text-stone-300'}`}
        />
      ))}
    </span>
  );
}
