"""Server-side store for admin-added products (stdlib sqlite3 — no ORM).

Replaces the browser-only localStorage store with a real database, so products
an admin adds persist across devices and browsers. The frontend keeps a
localStorage mirror for synchronous catalogue rendering and syncs it from here.
"""

from __future__ import annotations

import json
import sqlite3
import threading

from . import db

_SCHEMA = """
    CREATE TABLE IF NOT EXISTS custom_products (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        category TEXT NOT NULL,
        gender TEXT NOT NULL,
        price_usd REAL NOT NULL,
        tagline TEXT,
        description TEXT,
        color_name TEXT,
        color_swatch TEXT,
        color_family TEXT,
        images TEXT,         -- JSON array of data URLs / image srcs
        created_at INTEGER
    )
"""
_LOCK = threading.Lock()

_COLUMNS = [
    "id", "name", "category", "gender", "price_usd", "tagline", "description",
    "color_name", "color_swatch", "color_family", "images", "created_at",
]


def _connect() -> sqlite3.Connection:
    return db.connect("custom_products.db", _SCHEMA)


def _row_to_product(row: sqlite3.Row) -> dict:
    """Return the camelCase shape the frontend's RawCustomProduct expects."""
    try:
        images = json.loads(row["images"]) if row["images"] else []
    except (ValueError, TypeError):
        images = []
    return {
        "id": row["id"],
        "name": row["name"],
        "category": row["category"],
        "gender": row["gender"],
        "priceUsd": row["price_usd"],
        "tagline": row["tagline"] or "",
        "description": row["description"] or "",
        "colorName": row["color_name"] or "",
        "colorSwatch": row["color_swatch"] or "#cccccc",
        "colorFamily": row["color_family"] or "neutral",
        "images": images if isinstance(images, list) else [],
        "createdAt": row["created_at"] or 0,
    }


def list_all() -> list[dict]:
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM custom_products ORDER BY created_at DESC"
        ).fetchall()
    return [_row_to_product(r) for r in rows]


def upsert(p: dict) -> dict:
    """Insert or replace one product; returns the stored product."""
    images = p.get("images")
    if not isinstance(images, list):
        images = [images] if images else []
    record = {
        "id": str(p["id"]),
        "name": str(p.get("name", "")).strip() or "Untitled",
        "category": str(p.get("category", "")).strip() or "Other",
        "gender": p.get("gender") if p.get("gender") in ("Women", "Men", "Unisex") else "Unisex",
        "price_usd": float(p.get("priceUsd") or 0),
        "tagline": str(p.get("tagline", "")),
        "description": str(p.get("description", "")),
        "color_name": str(p.get("colorName", "")),
        "color_swatch": str(p.get("colorSwatch", "")),
        "color_family": str(p.get("colorFamily", "")),
        "images": json.dumps([str(i) for i in images]),
        "created_at": int(p.get("createdAt") or 0),
    }
    with _LOCK, _connect() as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO custom_products ({', '.join(_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in _COLUMNS)})",
            [record[c] for c in _COLUMNS],
        )
        row = conn.execute("SELECT * FROM custom_products WHERE id = ?", (record["id"],)).fetchone()
    return _row_to_product(row)


def delete(product_id: str) -> bool:
    with _LOCK, _connect() as conn:
        cur = conn.execute("DELETE FROM custom_products WHERE id = ?", (str(product_id),))
    return cur.rowcount > 0
