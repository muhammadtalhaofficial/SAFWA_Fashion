// Custom products added by the admin.
//
// Source of truth is the backend sqlite store (/api/products/custom). The
// browser keeps a localStorage MIRROR so the catalogue can merge custom
// products synchronously; it is refreshed from the server on load and written
// through on every change. If the server is offline, the mirror still works
// (local-only), so the admin flow never breaks.

import type { Category, ColorOption } from '../data/products';
import { apiBase, authHeader } from './apiBase';

const KEY = 'safwa.customProducts.v1';
export const CATALOG_EVENT = 'safwa:catalog-changed';

/** The minimal fields the admin form captures; the catalogue hydrates the rest. */
export interface RawCustomProduct {
  id: string;
  name: string;
  category: Category;
  gender: 'Women' | 'Men' | 'Unisex';
  priceUsd: number;
  tagline: string;
  description: string;
  colorName: string;
  colorSwatch: string;
  colorFamily: ColorOption['family'];
  /** Optional uploaded product image(s), stored as (resized) data URLs. */
  image?: string;
  images?: string[];
  createdAt: number;
}

/* --------------------------- local mirror --------------------------- */
export function getRawCustomProducts(): RawCustomProduct[] {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return [];
    const list = JSON.parse(raw);
    return Array.isArray(list) ? (list as RawCustomProduct[]) : [];
  } catch {
    return [];
  }
}

function write(list: RawCustomProduct[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(list));
    window.dispatchEvent(new Event(CATALOG_EVENT));
  } catch {
    /* ignore quota / privacy-mode errors */
  }
}

/** Slugify a name into a unique product id. */
function makeId(name: string, existing: Set<string>): string {
  const base = `custom-${name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '')}` || 'custom-item';
  let id = base;
  let n = 2;
  while (existing.has(id)) id = `${base}-${n++}`;
  return id;
}

/* ------------------------- server write-through ------------------------- */
function serverSave(record: RawCustomProduct): void {
  // Fire-and-forget: the local mirror already updated the UI. Admin-protected.
  fetch(`${apiBase()}/api/products/custom`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeader() },
    body: JSON.stringify(record),
  }).catch(() => {
    /* offline — local mirror still holds it */
  });
}

function serverDelete(id: string): void {
  fetch(`${apiBase()}/api/products/custom/${encodeURIComponent(id)}`, {
    method: 'DELETE',
    headers: authHeader(),
  }).catch(() => {});
}

/**
 * Refresh the local mirror from the server (called on app load). On success the
 * mirror is replaced with the server list and the catalogue re-reads; on failure
 * the existing local mirror is kept.
 */
export async function syncCustomProductsFromServer(): Promise<void> {
  try {
    const res = await fetch(`${apiBase()}/api/products/custom`);
    if (!res.ok) return;
    const data = (await res.json()) as { products?: RawCustomProduct[] };
    if (Array.isArray(data.products)) write(data.products);
  } catch {
    /* offline — keep the local mirror */
  }
}

/* ------------------------------- mutations ------------------------------- */
export function addCustomProduct(
  input: Omit<RawCustomProduct, 'id' | 'createdAt'>,
): RawCustomProduct {
  const list = getRawCustomProducts();
  const id = makeId(input.name, new Set(list.map((p) => p.id)));
  const record: RawCustomProduct = { ...input, id, createdAt: Date.now() };
  write([record, ...list]);
  serverSave(record);
  return record;
}

export function removeCustomProduct(id: string): void {
  write(getRawCustomProducts().filter((p) => p.id !== id));
  serverDelete(id);
}

export function updateCustomProduct(
  id: string,
  patch: Partial<Omit<RawCustomProduct, 'id' | 'createdAt'>>,
): void {
  const next = getRawCustomProducts().map((p) => (p.id === id ? { ...p, ...patch } : p));
  write(next);
  const updated = next.find((p) => p.id === id);
  if (updated) serverSave(updated);
}
