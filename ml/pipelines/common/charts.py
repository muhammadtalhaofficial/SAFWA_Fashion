"""Hand-written SVG charts (matplotlib is blocked on this machine).

Monochrome to match the admin console: ink #1a1714, greys, red only for warnings.
Every function writes one .svg and returns its path.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

INK, GREY, LIGHT, BG, RED = "#1a1714", "#737373", "#e5e5e5", "#ffffff", "#b91c1c"
FONT = 'font-family="Helvetica, Arial, sans-serif"'


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _num(v: float) -> str:
    a = abs(v)
    if a >= 1e6:
        return f"{v/1e6:.1f}M"
    if a >= 1e3:
        return f"{v/1e3:.1f}k"
    if a >= 10 or v == int(v):
        return f"{v:.0f}"
    return f"{v:.2f}"


def _save(path: Path, parts: list[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts + ["</svg>"]), encoding="utf-8")
    return path


def _open(w: int, h: int, title: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" {FONT}>',
            f'<rect width="{w}" height="{h}" fill="{BG}"/>',
            f'<text x="16" y="24" font-size="14" font-weight="700" fill="{INK}">{_esc(title)}</text>']


def histogram(values, path, title: str, bins: int = 30, xlabel: str = "", clip_pct: float | None = 99.5):
    arr = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=float)
    if clip_pct and arr.size:
        arr = arr[arr <= np.percentile(arr, clip_pct)]
    W, H, L, R, T, B = 560, 300, 56, 16, 40, 44
    p = _open(W, H, title)
    if arr.size == 0:
        return _save(path, p)
    counts, edges = np.histogram(arr, bins=bins)
    top = counts.max() or 1
    pw, ph = W - L - R, H - T - B
    bw = pw / len(counts)
    for i, c in enumerate(counts):
        h = ph * c / top
        p.append(f'<rect x="{L + i*bw:.1f}" y="{T + ph - h:.1f}" width="{max(bw-1, 1):.1f}" height="{h:.1f}" fill="{INK}"/>')
    for t in range(5):
        y = T + ph * (1 - t / 4)
        p.append(f'<line x1="{L}" x2="{W-R}" y1="{y:.1f}" y2="{y:.1f}" stroke="{LIGHT}"/>')
        p.append(f'<text x="{L-6}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="{GREY}">{_num(top*t/4)}</text>')
    for t in range(6):
        x = L + pw * t / 5
        v = edges[0] + (edges[-1] - edges[0]) * t / 5
        p.append(f'<text x="{x:.1f}" y="{H-B+16}" text-anchor="middle" font-size="10" fill="{GREY}">{_num(v)}</text>')
    if xlabel:
        p.append(f'<text x="{L + pw/2}" y="{H-8}" text-anchor="middle" font-size="11" fill="{GREY}">{_esc(xlabel)}</text>')
    if clip_pct:
        p.append(f'<text x="{W-R}" y="24" text-anchor="end" font-size="9" fill="{GREY}">top {100-clip_pct:.1f}% of values not drawn</text>')
    return _save(path, p)


def bars(labels, values, path, title: str, horizontal: bool = True, value_fmt=None, highlight: set | None = None):
    labels = [str(l) for l in labels]
    values = [float(v) for v in values]
    fmt = value_fmt or _num
    highlight = highlight or set()
    if horizontal:
        rowh = 22
        W, L, R, T = 620, 190, 70, 40
        H = T + rowh * len(labels) + 16
        p = _open(W, H, title)
        top = max(values + [1e-12])
        for i, (lab, v) in enumerate(zip(labels, values)):
            y = T + i * rowh
            w = (W - L - R) * max(v, 0) / top
            col = RED if lab in highlight else INK
            p.append(f'<text x="{L-8}" y="{y+14}" text-anchor="end" font-size="11" fill="{INK}">{_esc(lab[:30])}</text>')
            p.append(f'<rect x="{L}" y="{y+4}" width="{w:.1f}" height="{rowh-8}" fill="{col}"/>')
            p.append(f'<text x="{L+w+6:.1f}" y="{y+14}" font-size="10" fill="{GREY}">{_esc(fmt(v))}</text>')
        return _save(path, p)
    W, H, L, R, T, B = max(360, 60 * len(labels) + 80), 300, 56, 16, 40, 60
    p = _open(W, H, title)
    top = max(values + [1e-12])
    pw, ph = W - L - R, H - T - B
    bw = pw / len(labels)
    for i, (lab, v) in enumerate(zip(labels, values)):
        h = ph * max(v, 0) / top
        x = L + i * bw
        col = RED if lab in highlight else INK
        p.append(f'<rect x="{x + bw*0.15:.1f}" y="{T+ph-h:.1f}" width="{bw*0.7:.1f}" height="{h:.1f}" fill="{col}"/>')
        p.append(f'<text x="{x + bw/2:.1f}" y="{T+ph-h-4:.1f}" text-anchor="middle" font-size="10" fill="{GREY}">{_esc(fmt(v))}</text>')
        p.append(f'<text x="{x + bw/2:.1f}" y="{H-B+16}" text-anchor="middle" font-size="10" fill="{INK}">{_esc(lab[:14])}</text>')
    return _save(path, p)


def heatmap(names, matrix, path, title: str, signed: bool = True):
    n = len(names)
    cell = max(26, min(44, 520 // max(n, 1)))
    L, T = 150, 40
    W, H = L + cell * n + 20, T + cell * n + 120
    p = _open(W, H, title)
    m = np.asarray(matrix, dtype=float)
    for i in range(n):
        p.append(f'<text x="{L-6}" y="{T + i*cell + cell/2 + 4}" text-anchor="end" font-size="10" fill="{INK}">{_esc(names[i][:22])}</text>')
        p.append(f'<text transform="translate({L + i*cell + cell/2 + 4},{T + n*cell + 6}) rotate(60)" font-size="10" fill="{INK}">{_esc(names[i][:22])}</text>')
        for j in range(n):
            v = m[i, j]
            if math.isnan(v):
                fill, txt = LIGHT, "—"
            else:
                a = min(abs(v), 1.0)
                # dark = strong positive, red = strong negative
                base = (26, 23, 20) if (v >= 0 or not signed) else (185, 28, 28)
                rgb = tuple(int(255 - (255 - c) * a) for c in base)
                fill, txt = f"rgb{rgb}", f"{v:.2f}"
            tc = "#ffffff" if (not math.isnan(v) and abs(v) > 0.55) else INK
            p.append(f'<rect x="{L + j*cell}" y="{T + i*cell}" width="{cell-1}" height="{cell-1}" fill="{fill}"/>')
            p.append(f'<text x="{L + j*cell + cell/2}" y="{T + i*cell + cell/2 + 3}" text-anchor="middle" font-size="8" fill="{tc}">{txt}</text>')
    return _save(path, p)


def lines(series: dict, path, title: str, xlabel: str = "", ylabel: str = "", x_values=None):
    """series: {name: [y...]}; all series share the x axis (index or x_values)."""
    W, H, L, R, T, B = 620, 320, 60, 140, 40, 44
    p = _open(W, H, title)
    ys = [y for s in series.values() for y in s if y is not None]
    if not ys:
        return _save(path, p)
    lo, hi = min(ys), max(ys)
    if hi == lo:
        hi = lo + 1
    n = max(len(s) for s in series.values())
    pw, ph = W - L - R, H - T - B
    shades = [INK, "#a3a3a3", RED, "#525252", "#d4d4d4", "#7f1d1d"]
    for t in range(5):
        y = T + ph * (1 - t / 4)
        p.append(f'<line x1="{L}" x2="{L+pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{LIGHT}"/>')
        p.append(f'<text x="{L-6}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="{GREY}">{_num(lo + (hi-lo)*t/4)}</text>')
    for k, (name, s) in enumerate(series.items()):
        pts = [(L + pw * i / max(n - 1, 1), T + ph * (1 - (y - lo) / (hi - lo))) for i, y in enumerate(s) if y is not None]
        col = shades[k % len(shades)]
        p.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        p.append(f'<rect x="{L+pw+12}" y="{T + k*18}" width="10" height="10" fill="{col}"/>')
        p.append(f'<text x="{L+pw+26}" y="{T + k*18 + 9}" font-size="10" fill="{INK}">{_esc(name[:18])}</text>')
    xv = x_values or list(range(1, n + 1))
    for t in range(6):
        i = round((n - 1) * t / 5)
        x = L + pw * i / max(n - 1, 1)
        p.append(f'<text x="{x:.1f}" y="{H-B+16}" text-anchor="middle" font-size="10" fill="{GREY}">{_esc(xv[i] if i < len(xv) else "")}</text>')
    if xlabel:
        p.append(f'<text x="{L + pw/2}" y="{H-8}" text-anchor="middle" font-size="11" fill="{GREY}">{_esc(xlabel)}</text>')
    if ylabel:
        p.append(f'<text transform="translate(14,{T+ph/2}) rotate(-90)" text-anchor="middle" font-size="11" fill="{GREY}">{_esc(ylabel)}</text>')
    return _save(path, p)


def confusion_matrix(cm, labels, path, title: str):
    cm = np.asarray(cm)
    n = len(labels)
    cell, L, T = 80, 110, 60
    W, H = L + cell * n + 30, T + cell * n + 50
    p = _open(W, H, title)
    p.append(f'<text x="{L + cell*n/2}" y="{T-10}" text-anchor="middle" font-size="11" fill="{GREY}">predicted</text>')
    p.append(f'<text transform="translate(20,{T + cell*n/2}) rotate(-90)" text-anchor="middle" font-size="11" fill="{GREY}">actual</text>')
    rows = cm.sum(axis=1, keepdims=True)
    share = cm / np.where(rows == 0, 1, rows)
    for i in range(n):
        p.append(f'<text x="{L-8}" y="{T + i*cell + cell/2 + 4}" text-anchor="end" font-size="11" fill="{INK}">{_esc(labels[i])}</text>')
        p.append(f'<text x="{L + i*cell + cell/2}" y="{T + n*cell + 16}" text-anchor="middle" font-size="11" fill="{INK}">{_esc(labels[i])}</text>')
        for j in range(n):
            a = float(share[i, j])
            v = int(255 - 229 * a)
            fill = f"rgb({v},{int(255-232*a)},{int(255-235*a)})"
            tc = "#ffffff" if a > 0.5 else INK
            p.append(f'<rect x="{L + j*cell}" y="{T + i*cell}" width="{cell-2}" height="{cell-2}" fill="{fill}"/>')
            p.append(f'<text x="{L + j*cell + cell/2}" y="{T + i*cell + cell/2}" text-anchor="middle" font-size="12" fill="{tc}">{cm[i, j]:,}</text>')
            p.append(f'<text x="{L + j*cell + cell/2}" y="{T + i*cell + cell/2 + 15}" text-anchor="middle" font-size="9" fill="{tc}">{a*100:.0f}%</text>')
    return _save(path, p)


def roc_curves(curves: dict, path, title: str):
    """curves: {name: (fpr list, tpr list, auc)}."""
    W, H, L, T, S = 520, 420, 50, 40, 330
    p = _open(W, H, title)
    p.append(f'<rect x="{L}" y="{T}" width="{S}" height="{S}" fill="none" stroke="{LIGHT}"/>')
    p.append(f'<line x1="{L}" y1="{T+S}" x2="{L+S}" y2="{T}" stroke="{LIGHT}" stroke-dasharray="4 4"/>')
    shades = [INK, RED, "#a3a3a3", "#525252", "#d4d4d4"]
    for k, (name, (fpr, tpr, auc)) in enumerate(curves.items()):
        step = max(1, len(fpr) // 400)
        pts = " ".join(f"{L + S*x:.1f},{T + S*(1-y):.1f}" for x, y in list(zip(fpr, tpr))[::step] + [(fpr[-1], tpr[-1])])
        col = shades[k % len(shades)]
        p.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{pts}"/>')
        p.append(f'<rect x="{L+S+10}" y="{T + k*18}" width="10" height="10" fill="{col}"/>')
        p.append(f'<text x="{L+S+24}" y="{T + k*18 + 9}" font-size="10" fill="{INK}">{_esc(name[:14])} {auc:.3f}</text>')
    p.append(f'<text x="{L+S/2}" y="{T+S+28}" text-anchor="middle" font-size="11" fill="{GREY}">false positive rate</text>')
    p.append(f'<text transform="translate(16,{T+S/2}) rotate(-90)" text-anchor="middle" font-size="11" fill="{GREY}">true positive rate</text>')
    return _save(path, p)
