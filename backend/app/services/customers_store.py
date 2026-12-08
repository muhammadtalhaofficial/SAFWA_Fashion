"""Customer accounts (stdlib sqlite3). Passwords are PBKDF2-hashed, never stored
in plaintext. One row per account, email unique (case-insensitive).
"""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid

from . import auth, db

_SCHEMA = """
    CREATE TABLE IF NOT EXISTS customers (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,   -- stored lowercased
        salt TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        created_at INTEGER
    )
"""
_LOCK = threading.Lock()


class EmailTaken(Exception):
    pass


def _connect() -> sqlite3.Connection:
    return db.connect("customers.db", _SCHEMA)


def _public(row: sqlite3.Row) -> dict:
    """Account fields safe to return to the client (never the hash/salt)."""
    return {"id": row["id"], "name": row["name"], "email": row["email"]}


def register(name: str, email: str, password: str) -> dict:
    email = (email or "").strip().lower()
    name = (name or "").strip() or "Customer"
    salt, pwd_hash = auth.hash_password(password)
    record = {
        "id": f"cust-{uuid.uuid4().hex[:12]}",
        "name": name,
        "email": email,
        "salt": salt,
        "password_hash": pwd_hash,
        "created_at": int(time.time() * 1000),
    }
    with _LOCK, _connect() as conn:
        exists = conn.execute("SELECT 1 FROM customers WHERE email = ?", (email,)).fetchone()
        if exists:
            raise EmailTaken(email)
        conn.execute(
            "INSERT INTO customers (id, name, email, salt, password_hash, created_at) "
            "VALUES (:id, :name, :email, :salt, :password_hash, :created_at)",
            record,
        )
        row = conn.execute("SELECT * FROM customers WHERE id = ?", (record["id"],)).fetchone()
    return _public(row)


def authenticate(email: str, password: str) -> dict | None:
    """Return the public account if email+password match, else None."""
    email = (email or "").strip().lower()
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT * FROM customers WHERE email = ?", (email,)).fetchone()
    if not row:
        return None
    if not auth.verify_password(password, row["salt"], row["password_hash"]):
        return None
    return _public(row)


def by_email(email: str) -> dict | None:
    email = (email or "").strip().lower()
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT * FROM customers WHERE email = ?", (email,)).fetchone()
    return _public(row) if row else None
