"""Store for real customer reviews (stdlib sqlite3).

Reviews written on the storefront are persisted here and classified by the
trained Naive-Bayes sentiment model, so the admin analytics can report on LIVE
feedback alongside the dataset-trained metrics.

Sentiment: the trained text model reads the words. When it finds a clear lean (positive or
negative), that is the review's sentiment. When the text has no clear lean (neutral), the
shopper's own stars decide (4-5 positive, 3 neutral, 1-2 negative), and `sentimentFrom`
says so. When the stars and the words point opposite ways the review is flagged
(`ratingMismatch`), e.g. 4 of 5 stars but "bad product, I don't like it".

Each review says what it is about: "product" (the item itself: fit, fabric, quality) or
"store" (shopping with SAFWA: delivery, packaging, service). Store reviews are still
written from a product page, so they keep that product's id, but they do not count
toward the product's rating.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from collections import Counter
from typing import Callable

from . import db

_SCHEMA = """
    CREATE TABLE IF NOT EXISTS reviews (
        id TEXT PRIMARY KEY,
        product_id TEXT,
        author TEXT,
        rating INTEGER,
        text TEXT,
        sentiment TEXT,     -- negative | neutral | positive (final label, see sentiment_for)
        created_at INTEGER,
        about TEXT DEFAULT 'product',  -- product | store
        text_sentiment TEXT,           -- the text model's own label
        sentiment_from TEXT            -- text | stars
    )
"""
# Columns added after the first version of the table, with their type.
_ADDED = {"about": "TEXT DEFAULT 'product'", "text_sentiment": "TEXT", "sentiment_from": "TEXT"}
ABOUT = ("product", "store")
SENTIMENTS = ("positive", "neutral", "negative")
_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = db.connect("reviews.db", _SCHEMA)
    # Databases made before these columns existed get them added (old reviews were all product reviews).
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(reviews)")}
    for name, kind in _ADDED.items():
        if name not in cols:
            conn.execute(f"ALTER TABLE reviews ADD COLUMN {name} {kind}")
    return conn


def stars_sentiment(rating: int) -> str:
    """Same bands as the model's training labels (RentTheRunway 8-10 / 6 / 2-4 out of 10)."""
    return "positive" if rating >= 4 else "negative" if rating <= 2 else "neutral"


def sentiment_for(text_label: str | None, rating: int) -> tuple[str | None, str | None]:
    """(final sentiment, where it came from). The text decides when it leans positive or
    negative; a neutral text (no clear lean) takes the shopper's stars."""
    if text_label in ("positive", "negative"):
        return text_label, "text"
    if text_label == "neutral":
        return stars_sentiment(rating), "stars"
    return None, None


def _rating_mismatch(rating: int, text_label: str | None) -> bool:
    """The stars and the words disagree, e.g. 4 of 5 stars but the text is negative."""
    return (text_label == "negative" and rating >= 4) or (text_label == "positive" and rating <= 2)


def _row(r: sqlite3.Row) -> dict:
    return {
        "id": r["id"],
        "productId": r["product_id"],
        "author": r["author"],
        "rating": r["rating"],
        "text": r["text"],
        "sentiment": r["sentiment"],
        "textSentiment": r["text_sentiment"],
        "sentimentFrom": r["sentiment_from"],
        "about": r["about"] if r["about"] in ABOUT else "product",
        "ratingMismatch": _rating_mismatch(r["rating"], r["text_sentiment"]),
        "createdAt": r["created_at"],
    }


def create(product_id: str, author: str, rating: int, text: str, text_label: str | None, about: str = "product") -> dict:
    rating = max(1, min(5, int(rating or 5)))
    sentiment, source = sentiment_for(text_label, rating)
    review = {
        "id": f"rev-{uuid.uuid4().hex[:10]}",
        "product_id": str(product_id),
        "author": (author or "Anonymous").strip() or "Anonymous",
        "rating": rating,
        "text": str(text or "").strip(),
        "sentiment": sentiment,
        "created_at": int(time.time() * 1000),
        "about": about if about in ABOUT else "product",
        "text_sentiment": text_label,
        "sentiment_from": source,
    }
    with _LOCK, _connect() as conn:
        conn.execute(
            "INSERT INTO reviews (id, product_id, author, rating, text, sentiment, created_at, about, "
            "text_sentiment, sentiment_from) VALUES (:id, :product_id, :author, :rating, :text, :sentiment, "
            ":created_at, :about, :text_sentiment, :sentiment_from)",
            review,
        )
        stored = conn.execute("SELECT * FROM reviews WHERE id = ?", (review["id"],)).fetchone()
    return _row(stored)


def rescore(classify: Callable[[str], str | None]) -> int:
    """Re-label every stored review with the current sentiment model (run when the backend
    starts, so reviews written before a retrain get the new model's label). Returns how many changed."""
    changed = 0
    with _LOCK, _connect() as conn:
        rows = conn.execute("SELECT id, text, rating, sentiment, text_sentiment, sentiment_from FROM reviews").fetchall()
        for r in rows:
            text_label = classify(r["text"] or "")
            if text_label is None:
                continue
            sentiment, source = sentiment_for(text_label, r["rating"])
            if (sentiment, text_label, source) != (r["sentiment"], r["text_sentiment"], r["sentiment_from"]):
                conn.execute(
                    "UPDATE reviews SET sentiment = ?, text_sentiment = ?, sentiment_from = ? WHERE id = ?",
                    (sentiment, text_label, source, r["id"]),
                )
                changed += 1
    return changed


def for_product(product_id: str) -> list[dict]:
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM reviews WHERE product_id = ? ORDER BY created_at DESC", (str(product_id),)
        ).fetchall()
    return [_row(r) for r in rows]


def _breakdown(reviews: list[dict]) -> dict:
    total = len(reviews)
    counts = Counter(r["sentiment"] for r in reviews if r["sentiment"])
    dist = {k: counts.get(k, 0) for k in SENTIMENTS}
    return {
        "total": total,
        "counts": dist,
        "distribution": {k: (round(100 * dist[k] / total, 1) if total else 0) for k in dist},
        "avg_rating": round(sum(r["rating"] for r in reviews) / total, 2) if total else 0,
    }


def summary() -> dict:
    with _LOCK, _connect() as conn:
        rows = conn.execute("SELECT * FROM reviews ORDER BY created_at DESC").fetchall()
    reviews = [_row(r) for r in rows]
    return {
        "status": "ok",
        **_breakdown(reviews),
        "by_about": {a: _breakdown([r for r in reviews if r["about"] == a]) for a in ABOUT},
        "recent_negative": [r for r in reviews if r["sentiment"] == "negative"][:5],
        "recent": reviews[:8],
        "mismatches": sum(1 for r in reviews if r["ratingMismatch"]),
    }
