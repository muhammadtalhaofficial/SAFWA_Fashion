"""Import the Outfitters catalogue into SAFWA.

Pulls the public Shopify product feed for the men's and women's collections,
keeps a balanced selection per product type, groups each colour's photos, and
writes:

  src/data/outfitters.json                    storefront catalogue
  backend/app/data/outfitters_catalog.json    same products for the ML API

Product names, prices, colours, sizes and photography belong to Outfitters
(outfitters.com.pk) and are used here for academic demonstration only.
`unitsSold` / `onHand` are simulated (deterministic per product) because the
store does not publish sales or stock figures.

Run:  python -I scripts/import_outfitters.py
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://outfitters.com.pk/collections/{handle}/products.json?limit=250&page={page}"
COLLECTIONS = {"Men": "men-view-all-collection", "Women": "women-view-all-collection"}
PER_TYPE = {"Men": 4, "Women": 4}
SKIP_TYPES = {"UNDERWEAR", "SOCKS", "FRAGRANCES", "FRAGRANCE", "GIFT CARD"}

# Outfitters product_type -> SAFWA category (also drives the outfit-pairing role).
CATEGORY = {
    "OUTERWEAR": "Outerwear", "SWEATSHIRTS": "Sweatshirts", "SWEATERS": "Sweaters",
    "SHIRTS": "Shirts", "TEES": "T-Shirts", "T-SHIRTS": "T-Shirts", "POLOS": "Polos",
    "JEANS": "Jeans", "TROUSERS": "Trousers", "SHORTS": "Shorts", "SKIRTS": "Skirts",
    "DRESSES": "Dresses", "DRESSES & JUMPSUITS": "Dresses", "JUMPSUITS": "Dresses",
    "TOPS": "Tops", "BLOUSES": "Tops", "ACTIVEWEAR (TOP)": "Activewear",
    "ACTIVEWEAR (BOTTOM)": "Activewear", "CLOSED SHOES": "Footwear", "OPEN SHOES": "Footwear",
    "SNEAKERS": "Footwear", "BAGS": "Accessories", "CAPS & HATS": "Accessories",
    "SUNGLASSES": "Accessories", "SCARVES & FOULARDS": "Accessories", "BELTS": "Accessories",
    "JEWELLERY": "Accessories", "JEWELRY": "Accessories", "ACCESSORIES": "Accessories",
    "SHIRTS/BLOUSES": "Shirts", "DRESSES & JUMP SUITS": "Dresses", "BELTS & BRACES": "Accessories",
    "WALLETS": "Accessories", "GLOVES": "Accessories",
}

LETTER = {
    "XXS": ((80, 84), (64, 68), (84, 88)), "XS": ((86, 91), (71, 76), (88, 93)),
    "S": ((91, 96), (76, 81), (93, 98)), "M": ((96, 101), (81, 86), (98, 102)),
    "L": ((101, 106), (87, 92), (102, 107)), "XL": ((106, 112), (92, 98), (107, 113)),
    "XXL": ((112, 118), (98, 104), (113, 119)), "XXXL": ((118, 124), (104, 110), (119, 125)),
}

COLOR_HEX = [
    ("caramel", "#b07a45"), ("mulberry", "#6e2a4a"), ("taupe", "#8b7d6b"),
    ("coconut milk", "#efe8da"), ("milk", "#efe8da"), ("antique white", "#ece4d4"),
    ("oatmeal", "#cbb89a"), ("anthracite", "#3a3c40"), ("skyway", "#9fc0e0"), ("ocean", "#3f6f8f"),
    ("peanut", "#b39276"), ("ember", "#9a3b2e"), ("clay", "#a0614a"), ("crimson", "#a01c2c"),
    ("coral", "#e88b7a"), ("twilight", "#2d3557"), ("persian", "#3352b0"), ("brown grey", "#8a7d70"),
    ("shadow grey", "#c9c3b6"), ("dark grey", "#55585c"), ("light grey", "#c4c4c4"), ("marl", "#9c9c9c"),
    ("dark blue", "#1f2c4f"), ("dark brown", "#3e2a1e"), ("dark olive", "#4b4f2a"),
    ("light purple", "#9a6fb0"), ("bright pink", "#d9608f"), ("medium", "#b9a98f"),
    ("off white", "#efece4"), ("ecru", "#e8e2d3"), ("cream", "#ece5d6"), ("ivory", "#efe9dc"),
    ("white", "#f6f6f3"), ("jet black", "#141414"), ("black", "#161616"), ("charcoal", "#36383b"),
    ("grey", "#8c8c8c"), ("gray", "#8c8c8c"), ("silver", "#bfc1c2"), ("navy", "#1f2a44"),
    ("denim", "#4a6a92"), ("indigo", "#2f3d73"), ("sky", "#8fb6d8"), ("light blue", "#a9c6e3"),
    ("blue", "#2f5fa8"), ("teal", "#2f7f7a"), ("mint", "#a8d8c0"), ("olive", "#6b6b3a"),
    ("moss", "#6b6b47"), ("sage", "#9caf88"), ("green", "#3f8f5a"), ("khaki", "#b8a47a"),
    ("khaaki", "#b8a47a"), ("beige", "#d8c7a8"), ("sand", "#d2bf9a"), ("stone", "#c9b998"),
    ("camel", "#b68a5e"), ("tan", "#b68a5e"), ("mustard", "#c99a2e"), ("yellow", "#e2c044"),
    ("orange", "#d9772b"), ("rust", "#a5512b"), ("brown", "#5a3b28"), ("chocolate", "#4a3225"),
    ("coffee", "#5b3e2b"), ("burgundy", "#5e1f2a"), ("maroon", "#5b1a22"), ("wine", "#5a1e2e"),
    ("red", "#b3262e"), ("pink", "#e8a7b8"), ("rose", "#d98a9b"), ("lilac", "#c3a8d6"),
    ("purple", "#6b4a8a"), ("lavender", "#b9a7d9"), ("gold", "#c9a648"), ("multi", "#9a8c7a"),
]


CACHE = ROOT / ".cache" / "outfitters"  # raw feed cache (gitignored); delete to refresh


def _get(url: str) -> dict:
    for attempt in range(6):  # polite retry on rate limiting
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            time.sleep(15 * (attempt + 1))
    return {}


def fetch(handle: str) -> list[dict]:
    cached = CACHE / f"{handle}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    out: list[dict] = []
    for page in range(1, 5):
        batch = _get(BASE.format(handle=handle, page=page)).get("products", [])
        out += batch
        if len(batch) < 250:
            break
        time.sleep(2)
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(out), encoding="utf-8")
    return out


def color_hex(name: str) -> str:
    n = name.lower()
    for key, hexv in COLOR_HEX:
        if key in n:
            return hexv
    return "#9a8c7a"


def family(hexv: str) -> str:
    r, g, b = (int(hexv[i : i + 2], 16) / 255 for i in (1, 3, 5))
    mx, mn = max(r, g, b), min(r, g, b)
    light, sat = (mx + mn) / 2, mx - mn
    if light < 0.25:
        return "dark"
    if sat < 0.12:
        return "neutral"
    if b >= r and b >= g:
        return "cool" if light < 0.7 else "bright"
    if g >= r and g >= b:
        return "cool"
    return "warm" if light < 0.62 else "bright"


def stem(url: str) -> str:
    name = url.split("/")[-1].split("?")[0]
    return re.split(r"[_\-.]", name)[0]


def size_row(size: str, in_stock: bool, kind: str) -> dict:
    s = size.upper().strip()
    if kind == "garment" and s in LETTER:
        chest, waist, hips = LETTER[s]
        return {"size": s, "chest": chest, "waist": waist, "hips": hips, "inStock": in_stock}
    if kind == "bottom" and s.isdigit():
        w = round(int(s) * 2.54)
        return {"size": s, "chest": (w + 12, w + 18), "waist": (w - 2, w + 2), "hips": (w + 14, w + 20), "inStock": in_stock}
    return {"size": s, "chest": (0, 0), "waist": (0, 0), "hips": (0, 0), "inStock": in_stock}


def text(body: str) -> tuple[str, str]:
    """Return (fit line, short description) from the product HTML."""
    plain = html.unescape(re.sub(r"<[^>]+>", "\n", body or ""))
    lines = [ln.strip() for ln in plain.splitlines() if ln.strip()]
    fit = ""
    for i, ln in enumerate(lines):
        if ln.upper().startswith("FIT"):
            rest = ln.split(":", 1)[1].strip(" :") if ":" in ln else ""
            if not rest and i + 1 < len(lines):
                rest = lines[i + 1]
            fit = rest.strip(" :").title()
            break
    desc = next((ln for ln in lines if len(ln) > 60), lines[0] if lines else "")
    return fit, desc[:320]


def sim(seed: str, lo: int, hi: int) -> int:
    h = int(hashlib.sha1(seed.encode()).hexdigest()[:8], 16)
    return lo + h % (hi - lo + 1)


def convert(p: dict, gender: str) -> dict | None:
    ptype = (p.get("product_type") or "").upper().strip()
    if ptype in SKIP_TYPES:
        return None
    category = CATEGORY.get(ptype, ptype.title() or "Accessories")
    color_opt = next((i for i, o in enumerate(p["options"]) if o["name"].lower() in ("color", "colour")), None)
    size_opt = next((i for i, o in enumerate(p["options"]) if o["name"].lower() == "size"), None)
    if color_opt is None or not p["images"]:
        return None

    variants = p["variants"]
    opt = lambda v, i: v.get(f"option{i + 1}") if i is not None else None  # noqa: E731

    # Photos per colour: the variant's featured image names a file stem shared
    # by every photo of that colourway (e.g. F0395101901-0.jpg, F0395101901_1.jpg).
    imgs = sorted(p["images"], key=lambda im: im["position"])
    groups: dict[str, list[str]] = {}
    for im in imgs:  # every angle, grouped by colourway file stem, in gallery order
        groups.setdefault(stem(im["src"]), []).append(im["src"])
    feat_of: dict[str, str | None] = {}
    for cname in p["options"][color_opt]["values"]:
        vs = [v for v in variants if opt(v, color_opt) == cname]
        feat = next(((v.get("featured_image") or {}).get("src") for v in vs if v.get("featured_image")), None)
        feat_of[cname] = stem(feat) if feat else None
    # Colours with no linked photo take the remaining unclaimed photo groups, in order.
    spare = [g for g in groups if g not in feat_of.values()]
    for cname, st in feat_of.items():
        if st is None and spare:
            feat_of[cname] = spare.pop(0)

    colors = []
    for cname in p["options"][color_opt]["values"]:
        own = groups.get(feat_of.get(cname) or "", [])
        if not own:
            continue
        vs = [v for v in variants if opt(v, color_opt) == cname]
        in_stock = [opt(v, size_opt) if size_opt is not None else "FREE" for v in vs if v["available"]]
        hexv = color_hex(cname)
        colors.append({
            "name": cname.title(), "swatch": hexv, "family": family(hexv), "images": own,
            "available": bool(in_stock), "sizesInStock": [str(x).upper() for x in in_stock],
        })
    if not colors:
        return None

    sizes = p["options"][size_opt]["values"] if size_opt is not None else ["FREE"]
    if any(re.search(r"\d+\s*Y$|\d+-\d+\s*M$", s.strip(), re.I) for s in sizes):
        return None  # juniors / kids item listed in the adult collection
    if category == "Footwear" or sizes == ["FREE"] or all(s.upper() in ("FREE", "OS", "ONE SIZE") for s in sizes):
        kind = "none"
    elif all(s.isdigit() for s in sizes):
        kind = "bottom"
    else:
        kind = "garment"
    chart = []
    for s in sizes:
        avail = any(v["available"] for v in variants if size_opt is None or opt(v, size_opt) == s)
        chart.append(size_row(s, avail, kind))

    price = float(variants[0]["price"])
    was = max(float(v.get("compare_at_price") or 0) for v in variants)
    fit, desc = text(p.get("body_html", ""))
    handle = p["handle"]
    slug = re.sub(r"[^a-z0-9]+", "-", p["title"].lower()).strip("-")
    pid = f"{slug}-{handle}"[:80]
    return {
        "id": pid,
        "name": p["title"].strip(),
        "category": category,
        "gender": gender,
        "priceUsd": price,  # store currency (PKR); field name kept for API compatibility
        "compareAtPrice": was if was > price else None,
        "tagline": f"{gender}'s {fit} Fit" if fit and gender in ("Men", "Women") else (f"{fit} Fit" if fit else gender),
        "description": desc,
        "rating": round(4.2 + sim(pid + "r", 0, 7) / 10, 1),
        "reviewCount": sim(pid + "c", 12, 380),
        "images": colors[0]["images"],
        "colors": colors,
        "materials": [fit + " fit"] if fit else [],
        "sizeChart": chart,
        "advisor": kind != "none",
        "featured": True,
        "isNew": False,  # set in main() from the listing date
        "_created": p.get("published_at") or p.get("created_at") or "",
        "unitsSold": sim(pid + "u", 180, 2600),
        "onHand": sim(pid + "h", 40, 900) if any(v["available"] for v in variants) else 0,
        "source": f"https://outfitters.com.pk/products/{handle}",
    }


def main() -> None:
    catalogue: list[dict] = []
    for gender, handle in COLLECTIONS.items():
        raw = fetch(handle)
        per_type: dict[str, int] = defaultdict(int)
        for p in raw:
            prod = convert(p, gender)
            cap = PER_TYPE[gender] + (4 if prod and prod["category"] == "Accessories" else 0)
            if not prod or per_type[prod["category"]] >= cap:
                continue
            per_type[prod["category"]] += 1
            catalogue.append(prod)
        print(f"{gender}: {len(raw)} fetched -> {sum(per_type.values())} kept {dict(per_type)}", file=sys.stderr)

    # "New In" = the most recently listed third of the selection.
    dates = sorted((p["_created"] for p in catalogue), reverse=True)
    cutoff = dates[len(dates) // 3] if dates else ""
    for p in catalogue:
        p["isNew"] = p.pop("_created") > cutoff

    (ROOT / "src/data/outfitters.json").write_text(json.dumps(catalogue, indent=1, ensure_ascii=False), encoding="utf-8")
    backend = [
        {
            "id": p["id"], "name": p["name"], "category": p["category"], "gender": p["gender"],
            "priceUsd": p["priceUsd"],
            "colors": [
                {"name": c["name"], "family": c["family"], "swatch": c["swatch"],
                 "available": c["available"], "sizesInStock": c["sizesInStock"]}
                for c in p["colors"]
            ],
            "sizeChart": p["sizeChart"], "advisor": p["advisor"],
            "unitsSold": p["unitsSold"], "onHand": p["onHand"],
        }
        for p in catalogue
    ]
    (ROOT / "backend/app/data/outfitters_catalog.json").write_text(json.dumps(backend, indent=1), encoding="utf-8")
    print(f"wrote {len(catalogue)} products", file=sys.stderr)


if __name__ == "__main__":
    main()
