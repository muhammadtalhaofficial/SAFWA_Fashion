"""Order store for the mock checkout (stdlib sqlite3).

Checkout is a demonstration flow: it records a real order server-side (so the
admin can list orders) but takes NO payment and processes nothing. Card details
are never collected.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid

from . import db

_SCHEMA = """
    CREATE TABLE IF NOT EXISTS orders (
        id TEXT PRIMARY KEY,
        customer_name TEXT,
        email TEXT,
        address TEXT,
        items TEXT,          -- JSON array of {productId, name, size, colorName, qty, priceUsd}
        subtotal REAL,
        shipping REAL,
        total REAL,
        status TEXT,
        created_at INTEGER
    )
"""
_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = db.connect("orders.db", _SCHEMA)
    # Migration: link orders to a signed-in customer account.
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(orders)").fetchall()}
    if "customer_email" not in cols:
        conn.execute("ALTER TABLE orders ADD COLUMN customer_email TEXT")
    return conn


def _row_to_order(row: sqlite3.Row) -> dict:
    try:
        items = json.loads(row["items"]) if row["items"] else []
    except (ValueError, TypeError):
        items = []
    return {
        "id": row["id"],
        "customerName": row["customer_name"],
        "email": row["email"],
        "customerEmail": row["customer_email"],  # the signed-in account, if any
        "address": row["address"],
        "items": items,
        "subtotal": row["subtotal"],
        "shipping": row["shipping"],
        "total": row["total"],
        "status": row["status"],
        "createdAt": row["created_at"],
    }


def create(payload: dict, customer_email: str | None = None) -> dict:
    items = payload.get("items") or []
    subtotal = round(sum(float(i.get("priceUsd", 0)) * int(i.get("qty", 1)) for i in items), 2)
    # Amounts are stored in PKR; the storefront shows dollars at 280 PKR per USD.
    # Free shipping from $50 (PKR 14,000), otherwise $5 (PKR 1,400).
    shipping = 0.0 if subtotal >= 14000 or subtotal == 0 else 1400.0
    total = round(subtotal + shipping, 2)
    order = {
        "id": f"SAFWA-{uuid.uuid4().hex[:8].upper()}",
        "customer_name": str(payload.get("customerName", "")).strip() or "Guest",
        "email": str(payload.get("email", "")).strip(),
        "address": str(payload.get("address", "")).strip(),
        "items": json.dumps(items),
        "subtotal": subtotal,
        "shipping": shipping,
        "total": total,
        "status": "received",
        "created_at": int(time.time() * 1000),
        "customer_email": (customer_email or "").strip().lower() or None,
    }
    with _LOCK, _connect() as conn:
        conn.execute(
            "INSERT INTO orders (id, customer_name, email, address, items, subtotal, shipping, total, status, created_at, customer_email) "
            "VALUES (:id, :customer_name, :email, :address, :items, :subtotal, :shipping, :total, :status, :created_at, :customer_email)",
            order,
        )
        row = conn.execute("SELECT * FROM orders WHERE id = ?", (order["id"],)).fetchone()
    return _row_to_order(row)


def list_all(limit: int = 100) -> list[dict]:
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM orders ORDER BY created_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [_row_to_order(r) for r in rows]


def for_customer(email: str, limit: int = 100) -> list[dict]:
    """Orders placed by a signed-in customer account (newest first)."""
    email = (email or "").strip().lower()
    with _LOCK, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM orders WHERE customer_email = ? ORDER BY created_at DESC LIMIT ?",
            (email, int(limit)),
        ).fetchall()
    return [_row_to_order(r) for r in rows]
