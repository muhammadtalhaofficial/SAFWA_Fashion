"""One way to open the backend's small SQLite files (customers, orders, products, reviews).

Each store keeps its own table definition; this opens the file (creating the folder and the
table on first use) and returns rows that can be read like dicts.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def connect(filename: str, schema: str) -> sqlite3.Connection:
    path = DATA / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute(schema)
    return conn
