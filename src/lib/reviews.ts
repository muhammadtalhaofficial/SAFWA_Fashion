// Product reviews. Persisted server-side (classified by the trained Naive-Bayes
// model) so the admin sentiment analytics reports on live feedback; a localStorage
// mirror gives instant display and an offline fallback.

import { apiBase } from './apiBase';

export type Sentiment = 'negative' | 'neutral' | 'positive';
/** What a review is about: the product itself, or shopping with SAFWA (delivery, service). */
export type ReviewAbout = 'product' | 'store';

export interface Review {
  id: string;
  productId: string;
  author: string;
  rating: number; // 1..5
  text: string;
  about: ReviewAbout;
  /** Final label: the text model's, or the stars' when the text is neutral (set by the server). */
  sentiment?: Sentiment;
  /** The text model's own label. */
  textSentiment?: Sentiment;
  sentimentFrom?: 'text' | 'stars';
  /** Stars and words point opposite ways (e.g. 4 stars, negative text). */
  ratingMismatch?: boolean;
  createdAt: number;
}

/** Same rule as the server (reviews_store.sentiment_for): the text decides when it leans
 *  positive or negative; a neutral text takes the stars (4-5 positive, 3 neutral, 1-2 negative). */
export function sentimentFor(text: Sentiment | undefined, rating: number): Pick<Review, 'sentiment' | 'sentimentFrom'> {
  if (text === 'positive' || text === 'negative') return { sentiment: text, sentimentFrom: 'text' };
  if (text === 'neutral')
    return { sentiment: rating >= 4 ? 'positive' : rating <= 2 ? 'negative' : 'neutral', sentimentFrom: 'stars' };
  return {};
}

/** Older mirrors have no `about`: they were all product reviews. */
const withAbout = (r: Review): Review => ({ ...r, about: r.about === 'store' ? 'store' : 'product' });

const KEY = 'safwa.reviews.v1';
export const REVIEWS_EVENT = 'safwa:reviews-changed';

function readAll(): Review[] {
  try {
    const raw = localStorage.getItem(KEY);
    const list = raw ? JSON.parse(raw) : [];
    return Array.isArray(list) ? (list as Review[]).map(withAbout) : [];
  } catch {
    return [];
  }
}

function writeAll(list: Review[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(list));
    window.dispatchEvent(new Event(REVIEWS_EVENT));
  } catch {
    /* ignore quota / privacy-mode errors */
  }
}

/** Reviews for one product, newest first. */
export function getReviews(productId: string): Review[] {
  return readAll()
    .filter((r) => r.productId === productId)
    .sort((a, b) => b.createdAt - a.createdAt);
}

export function addReview(input: Omit<Review, 'id' | 'createdAt'>): Review {
  const review: Review = {
    ...input,
    id: `rev-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    createdAt: Date.now(),
  };
  writeAll([review, ...readAll()]); // instant local display
  // Persist server-side (authoritative sentiment), then refresh from the server.
  fetch(`${apiBase()}/api/reviews`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      productId: input.productId,
      author: input.author,
      rating: input.rating,
      text: input.text,
      about: input.about,
    }),
  })
    .then((res) => (res.ok ? syncReviewsFromServer(input.productId) : undefined))
    .catch(() => {
      /* offline — local mirror still holds it */
    });
  return review;
}

/** Replace a product's reviews in the mirror with the server's (source of truth). */
export async function syncReviewsFromServer(productId: string): Promise<void> {
  try {
    const res = await fetch(`${apiBase()}/api/reviews?product_id=${encodeURIComponent(productId)}`);
    if (!res.ok) return;
    const data = (await res.json()) as { reviews?: Review[] };
    if (!Array.isArray(data.reviews)) return;
    const others = readAll().filter((r) => r.productId !== productId);
    writeAll([...data.reviews.map(withAbout), ...others]);
  } catch {
    /* offline — keep the local mirror */
  }
}
