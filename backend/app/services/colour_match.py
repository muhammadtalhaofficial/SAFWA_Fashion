"""AI Colour Match — colour-aware outfit building with live availability.

Colour matching works in the CIELAB colour space (Euclidean distance ≈ perceived
colour difference, ΔE76). Which colours *go together* is scored by a transparent
colour-harmony rule (neutrals, lightness contrast, similar or complementary hues).

1. `build_look(slots)` — the shopper describes a look ("white shirt + black
   trousers"). For each piece we return in-stock exact matches; if the exact
   piece is sold out or not stocked, we say so and offer the closest in-stock
   alternatives in the same colour from the same garment role (e.g. a white
   hoodie or tee instead of a sold-out white shirt).

2. `suggest_colours(product_id, colour)` — starting from one piece in a chosen
   colourway, rank catalogue colourways of complementary garments by a colour
   harmony score (neutrals, light/dark contrast, analogous hues) and return the
   best colours with in-stock pieces for each.
"""

from __future__ import annotations

import math

from ..data.catalog import PRODUCTS, get_product

# ---------------------------------------------------------------- colour maths


def _hex_to_lab(hexv: str) -> tuple[float, float, float]:
    h = hexv.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def delta_e(a: str, b: str) -> float:
    la, lb = _hex_to_lab(a), _hex_to_lab(b)
    return math.dist(la, lb)


def _chroma(hexv: str) -> float:
    _, a, b = _hex_to_lab(hexv)
    return math.hypot(a, b)


def _hue(hexv: str) -> float:
    _, a, b = _hex_to_lab(hexv)
    return math.degrees(math.atan2(b, a)) % 360


# Named reference colours the shopper can pick from (and that results are labelled with).
PALETTE: dict[str, str] = {
    "White": "#f6f6f3", "Off White": "#ece5d6", "Beige": "#d8c7a8", "Stone": "#c9b998",
    "Grey": "#8c8c8c", "Charcoal": "#36383b", "Black": "#161616", "Navy": "#1f2a44",
    "Blue": "#2f5fa8", "Light Blue": "#a9c6e3", "Denim": "#4a6a92", "Green": "#3f8f5a",
    "Olive": "#6b6b3a", "Brown": "#5a3b28", "Camel": "#b68a5e", "Burgundy": "#5e1f2a",
    "Red": "#b3262e", "Pink": "#e8a7b8", "Purple": "#6b4a8a", "Mustard": "#c99a2e",
}


def nearest_name(hexv: str) -> str:
    return min(PALETTE, key=lambda n: delta_e(PALETTE[n], hexv))


def resolve_colour(colour: str) -> str:
    """Accept a palette name ("white") or a hex ("#ffffff")."""
    if colour.startswith("#") and len(colour) == 7:
        return colour
    for name, hexv in PALETTE.items():
        if name.lower() == colour.strip().lower():
            return hexv
    return PALETTE["Black"]


# ------------------------------------------------------------ garment roles

_ROLE = {
    "shirts": "top", "t-shirts": "top", "polos": "top", "sweatshirts": "top",
    "sweaters": "top", "tops": "top", "dresses": "dress",
    "jeans": "bottom", "trousers": "bottom", "shorts": "bottom", "skirts": "bottom",
    "outerwear": "layer", "footwear": "footwear", "accessories": "accessory",
}
_BOTTOM_WORDS = ("trouser", "short", "legging", "jogger", "pant", "skirt", "jean")


def role_of(product: dict) -> str:
    cat = (product.get("category") or "").lower()
    if cat == "activewear":
        name = product.get("name", "").lower()
        return "bottom" if any(w in name for w in _BOTTOM_WORDS) else "top"
    return _ROLE.get(cat, "accessory")


ROLE_LABEL = {"top": "Tops", "bottom": "Bottoms", "layer": "Outerwear", "footwear": "Footwear",
              "dress": "Dresses", "accessory": "Accessories"}
_COMPLEMENT = {
    "top": ["bottom", "layer", "footwear"],
    "bottom": ["top", "layer", "footwear"],
    "layer": ["top", "bottom", "footwear"],
    "dress": ["layer", "footwear", "accessory"],
    "footwear": ["top", "bottom", "layer"],
    "accessory": ["top", "bottom", "layer"],
}

# ΔE below this reads as "the same colour" to a shopper.
SAME_COLOUR = 15.0


_SINGULAR = {"shirts": "shirt", "t-shirts": "t-shirt", "polos": "polo", "sweatshirts": "sweatshirt",
             "sweaters": "sweater", "dresses": "dress", "skirts": "skirt", "tops": "top"}


def _gender_ok(p: dict, gender: str | None) -> bool:
    return not gender or p["gender"] in (gender, "Unisex")


def _hit(p: dict, colour: dict, target: str) -> dict:
    return {
        "productId": p["id"],
        "name": p["name"],
        "category": p["category"],
        "colour": colour["name"],
        "colourHex": colour.get("swatch"),
        "available": bool(colour.get("available", p["onHand"] > 0)),
        "sizesInStock": colour.get("sizesInStock", []),
        "priceUsd": p["priceUsd"],
        "deltaE": round(delta_e(target, colour.get("swatch", "#888888")), 1),
    }


def _colourways(gender: str | None):
    for p in PRODUCTS:
        if not _gender_ok(p, gender):
            continue
        for c in p["colors"]:
            if c.get("swatch"):
                yield p, c


# ----------------------------------------------------------- 1 · build a look


def _match_slot(category: str, colour: str, gender: str | None, limit: int) -> dict:
    target = resolve_colour(colour)
    cat = category.strip().lower()
    want_role = _ROLE.get(cat, "top")
    label = f"{nearest_name(target)} {_SINGULAR.get(cat, category.lower())}"

    exact_all = [
        _hit(p, c, target)
        for p, c in _colourways(gender)
        if p["category"].lower() == cat and delta_e(target, c["swatch"]) <= SAME_COLOUR
    ]
    exact_all.sort(key=lambda h: h["deltaE"])
    exact_all = _dedupe(exact_all)
    in_stock = [h for h in exact_all if h["available"]]
    sold_out = [h for h in exact_all if not h["available"]]

    if in_stock:
        return {
            "request": label, "status": "available", "items": in_stock[:limit],
            "soldOut": sold_out[:2],
            "message": f"In stock: {len(in_stock)} {label.lower()} option(s).",
        }

    # Exact piece unavailable: same colour, same garment role, other categories.
    subs = [
        _hit(p, c, target)
        for p, c in _colourways(gender)
        if role_of(p) == want_role and p["category"].lower() != cat
        and c.get("available") and delta_e(target, c["swatch"]) <= SAME_COLOUR
    ]
    subs.sort(key=lambda h: h["deltaE"])
    reason = (
        f"The {label.lower()} is sold out" if sold_out
        else f"We don't have a {label.lower()} right now"
    )
    if subs:
        kinds = ", ".join(sorted({s["category"].lower() for s in subs[:limit]}))
        return {
            "request": label, "status": "substitute", "items": subs[:limit], "soldOut": sold_out[:2],
            "message": f"{reason} — here are similar {nearest_name(target).lower()} pieces instead ({kinds}).",
        }

    # Nothing in that colour: nearest in-stock colours of the same category/role.
    near = [
        _hit(p, c, target)
        for p, c in _colourways(gender)
        if (p["category"].lower() == cat or role_of(p) == want_role) and c.get("available")
    ]
    near.sort(key=lambda h: h["deltaE"])
    return {
        "request": label, "status": "closest", "items": near[:limit], "soldOut": sold_out[:2],
        "message": f"{reason}, and nothing close in that colour — these are the nearest shades in stock.",
    }


def _dedupe(hits: list[dict]) -> list[dict]:
    seen, out = set(), []
    for h in hits:
        key = (h["productId"], h["colour"])
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def build_look(slots: list[dict], gender: str | None = None, limit: int = 4) -> dict:
    results = [_match_slot(s.get("category", ""), s.get("colour", ""), gender, limit) for s in slots]
    return {
        "slots": results,
        "method": "CIELAB ΔE nearest-neighbour + garment-role substitution",
        "trained": False,
    }


# ------------------------------------------------------ 2 · suggest colours


def _harmony(anchor: str, other: str) -> float:
    """Higher = better pairing. Neutrals go with anything; light/dark contrast
    reads clean; analogous or complementary hues work for coloured pairs."""
    la, _, _ = _hex_to_lab(anchor)
    lo, _, _ = _hex_to_lab(other)
    ca, co = _chroma(anchor), _chroma(other)
    score = 0.0
    if co < 12:  # neutral partner
        score += 2.0
    if ca < 12 and co >= 12:  # neutral anchor + one colour
        score += 1.2
    score += min(abs(la - lo), 60) / 30  # lightness contrast (max +2)
    if ca >= 12 and co >= 12:
        dh = abs(_hue(anchor) - _hue(other)) % 360
        dh = min(dh, 360 - dh)
        if dh < 35:
            score += 1.0  # analogous
        elif 150 < dh < 210:
            score += 0.6  # complementary
        else:
            score -= 1.0  # clashing
    if delta_e(anchor, other) < 10:
        score -= 1.5  # near-identical: tonal, rarely the "best" pairing
    return score


_UPPER = {"top", "layer"}


def pair_score(anchor_hex: str, anchor_role: str, other_hex: str, other_role: str) -> tuple[float, str]:
    """How well two garment colours go together, 0..1: the transparent colour-harmony rule
    in CIELAB (neutrals go with everything, lightness contrast, similar or complementary
    hues), squashed to 0..1."""
    return 1 / (1 + math.exp(-(_harmony(anchor_hex, other_hex) - 2.5))), "rule"


def complete_the_look(product_id: str, colour: str | None, mode: str, limit: int = 4) -> dict:
    """'Complete the Look' strip: in-stock complementary pieces for the selected colourway.

    best     — highest pairing score
    matching — tonal: pairing score, favouring colours close to the anchor
    contrast — pairing score, favouring strong light/dark contrast
    """
    product = get_product(product_id)
    if product is None:
        return {"item_ids": [], "note": f"Unknown product {product_id}"}
    anchor_c = next((c for c in product["colors"] if colour and c["name"].lower() == colour.lower()), product["colors"][0])
    anchor = anchor_c.get("swatch", "#888888")
    anchor_role = role_of(product)
    gender = product["gender"] if product["gender"] in ("Men", "Women") else None
    wanted = set(_COMPLEMENT.get(anchor_role, ["top", "bottom"]))
    la = _hex_to_lab(anchor)

    best: dict[str, dict] = {}
    for p, c in _colourways(gender):
        role = role_of(p)
        if p["id"] == product_id or role not in wanted or not c.get("available"):
            continue
        prob, source = pair_score(anchor, anchor_role, c["swatch"], role)
        lo = _hex_to_lab(c["swatch"])
        if mode == "matching":
            rank = prob - math.dist(la, lo) / 100
        elif mode == "contrast":
            rank = prob + abs(la[0] - lo[0]) / 100
        else:
            rank = prob
        # Top + bottom pairs are the core of an outfit; rank them ahead of extras.
        if "bottom" in (anchor_role, role) and anchor_role != role:
            rank += 0.25
        if p["id"] not in best or rank > best[p["id"]]["rank"]:
            best[p["id"]] = {"rank": rank, "prob": prob, "source": source, "colour": c["name"]}

    # Greedy pick with variety: at most two picks per colour and per category.
    by_id = {p["id"]: p for p in PRODUCTS}
    ranked, colour_n, cat_n = [], {}, {}
    for pid, v in sorted(best.items(), key=lambda kv: kv[1]["rank"], reverse=True):
        cat = by_id[pid]["category"]
        fam = nearest_name(next(c["swatch"] for c in by_id[pid]["colors"] if c["name"] == v["colour"]))
        if colour_n.get(fam, 0) >= 2 or cat_n.get(cat, 0) >= 2:
            continue
        ranked.append((pid, v))
        colour_n[fam] = colour_n.get(fam, 0) + 1
        cat_n[cat] = cat_n.get(cat, 0) + 1
        if len(ranked) == limit:
            break
    label = {"best": "Best pairings", "matching": "Tonal pairings", "contrast": "High-contrast pairings"}[mode]
    note = f"{label} for {product['name']} in {anchor_c['name']}, in stock now"
    return {
        "item_ids": [pid for pid, _ in ranked],
        "colours": {pid: v["colour"] for pid, v in ranked},
        "scores": {pid: round(v["prob"], 3) for pid, v in ranked},
        "note": note + ".",
        "method": "colour-harmony rule",
        "trained": False,
    }


def suggest_colours(product_id: str, colour: str | None = None, limit: int = 3) -> dict:
    product = get_product(product_id)
    if product is None:
        return {"status": "unknown_product", "groups": []}
    anchor_c = next((c for c in product["colors"] if colour and c["name"].lower() == colour.lower()), product["colors"][0])
    anchor = anchor_c.get("swatch", "#888888")
    anchor_role = role_of(product)
    gender = product["gender"] if product["gender"] in ("Men", "Women") else None

    groups = []
    for role in _COMPLEMENT.get(anchor_role, ["top", "bottom"]):
        best_by_colour: dict[str, list[dict]] = {}
        scores: dict[str, tuple[float, str]] = {}
        for p, c in _colourways(gender):
            if p["id"] == product_id or role_of(p) != role or not c.get("available"):
                continue
            name = nearest_name(c["swatch"])
            hit = _hit(p, c, PALETTE[name])
            best_by_colour.setdefault(name, []).append(hit)
            # Score the real colourway (not the palette label) and keep the best one.
            s = pair_score(anchor, anchor_role, c["swatch"], role)
            if name not in scores or s[0] > scores[name][0]:
                scores[name] = s
        ranked = sorted(scores, key=lambda n: scores[n][0], reverse=True)[:limit]
        if not ranked:
            continue
        groups.append({
            "role": ROLE_LABEL[role],
            "source": scores[ranked[0]][1],
            "colours": [
                {
                    "colour": n, "hex": PALETTE[n], "score": round(scores[n][0], 3),
                    "source": scores[n][1],
                    "items": sorted(best_by_colour[n], key=lambda h: h["deltaE"])[:4],
                }
                for n in ranked
            ],
        })
    return {
        "anchor": {"productId": product_id, "name": product["name"], "colour": anchor_c["name"],
                   "colourFamily": nearest_name(anchor), "available": anchor_c.get("available", True)},
        "groups": groups,
        "palette": PALETTE,
        "method": "colour-harmony rule in CIELAB",
        "model": None,
        "trained": False,
    }
