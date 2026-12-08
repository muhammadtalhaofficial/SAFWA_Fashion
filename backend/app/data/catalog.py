"""Server-side SAFWA catalogue.

Mirrors the storefront catalogue (ids, PKR prices, colour families, size charts
and season-to-date sales) so the API can compute real recommendations, fit and
demand over the same data the frontend shows. Product imagery stays on the
frontend; the API only ever returns product *ids*, which the client resolves.
"""

from __future__ import annotations

import json
from pathlib import Path

# Catalogue imported from the Outfitters public product feed by
# scripts/import_outfitters.py (mirrors src/data/outfitters.json). Prices are PKR.
_IMPORTED = Path(__file__).with_name("outfitters_catalog.json")


def _load() -> list[dict]:
    rows = json.loads(_IMPORTED.read_text(encoding="utf-8"))
    for p in rows:
        for r in p["sizeChart"]:
            r["chest"], r["waist"], r["hips"] = tuple(r["chest"]), tuple(r["waist"]), tuple(r["hips"])
    return rows


PRODUCTS: list[dict] = _load()

_BY_ID = {p["id"]: p for p in PRODUCTS}


def get_product(product_id: str) -> dict | None:
    return _BY_ID.get(product_id)
