import { useEffect, useState } from 'react';
import { PackagePlus, Trash2, ExternalLink, Check, ImagePlus, X, Pencil } from 'lucide-react';
import { getAllCategories, type Category } from '../data/products';
import {
  addCustomProduct,
  CATALOG_EVENT,
  getRawCustomProducts,
  removeCustomProduct,
  updateCustomProduct,
  type RawCustomProduct,
} from '../lib/customProducts';
import { Link } from '../lib/router';
import { fromUsd, money, toUsd } from '../lib/format';
import { DataSource } from './DataSource';

const FAMILIES: RawCustomProduct['colorFamily'][] = ['neutral', 'warm', 'cool', 'dark', 'bright'];
const GENDERS: RawCustomProduct['gender'][] = ['Women', 'Men', 'Unisex'];
const NEW_CAT = '__new__';

const EMPTY = {
  name: '',
  category: 'Shirts' as Category,
  customCategory: '',
  gender: 'Unisex' as RawCustomProduct['gender'],
  priceUsd: 45,
  tagline: '',
  description: '',
  colorName: 'White',
  colorSwatch: '#f5f5f5',
  colorFamily: 'neutral' as RawCustomProduct['colorFamily'],
  images: [] as string[],
};

/** Resize an uploaded image to a data URL small enough for localStorage. */
function resizeImage(file: File, maxEdge = 720, quality = 0.82): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, maxEdge / Math.max(img.width, img.height));
        const w = Math.round(img.width * scale);
        const h = Math.round(img.height * scale);
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (!ctx) return reject(new Error('no canvas'));
        ctx.drawImage(img, 0, 0, w, h);
        resolve(canvas.toDataURL('image/jpeg', quality));
      };
      img.onerror = reject;
      img.src = reader.result as string;
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

export function AdminProducts() {
  const [form, setForm] = useState({ ...EMPTY });
  const [items, setItems] = useState<RawCustomProduct[]>([]);
  const [added, setAdded] = useState<string | null>(null);
  const [imgError, setImgError] = useState<string | null>(null);
  const [cats, setCats] = useState<Category[]>([]);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [selected, setSelected] = useState<Set<string>>(() => new Set());

  useEffect(() => {
    const refresh = () => {
      setItems(getRawCustomProducts());
      setCats(getAllCategories());
    };
    refresh();
    // Re-read when the catalogue changes (server sync on load, cross-tab edits).
    window.addEventListener(CATALOG_EVENT, refresh);
    window.addEventListener('storage', refresh);
    return () => {
      window.removeEventListener(CATALOG_EVENT, refresh);
      window.removeEventListener('storage', refresh);
    };
  }, []);

  const set = <K extends keyof typeof form>(k: K, v: (typeof form)[K]) =>
    setForm((f) => ({ ...f, [k]: v }));

  const addingNewCat = form.category === NEW_CAT;
  const resolvedCategory = (addingNewCat ? form.customCategory.trim() : form.category) as Category;
  const canSubmit =
    form.name.trim().length > 1 &&
    form.priceUsd > 0 &&
    form.tagline.trim().length > 0 &&
    (!addingNewCat || form.customCategory.trim().length > 0);

  const onFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    try {
      const resized = await Promise.all(Array.from(files).map((f) => resizeImage(f)));
      setForm((f) => ({ ...f, images: [...f.images, ...resized] }));
      setImgError(null);
    } catch {
      setImgError('Could not read one of those images.');
    }
  };

  const removeImageAt = (i: number) =>
    setForm((f) => ({ ...f, images: f.images.filter((_, j) => j !== i) }));

  const payload = () => ({
    name: form.name.trim(),
    category: resolvedCategory,
    gender: form.gender,
    priceUsd: fromUsd(form.priceUsd), // typed in dollars, stored in rupees
    tagline: form.tagline.trim(),
    description: form.description,
    colorName: form.colorName,
    colorSwatch: form.colorSwatch,
    colorFamily: form.colorFamily,
    images: form.images,
  });

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    if (editingId) {
      updateCustomProduct(editingId, payload());
      setAdded(editingId);
      setEditingId(null);
    } else {
      setAdded(addCustomProduct(payload()).id);
    }
    setItems(getRawCustomProducts());
    setCats(getAllCategories());
    setForm({ ...EMPTY });
    setTimeout(() => setAdded(null), 4000);
  };

  const startEdit = (p: RawCustomProduct) => {
    setEditingId(p.id);
    setForm({
      ...EMPTY,
      name: p.name,
      category: p.category,
      gender: p.gender,
      priceUsd: Math.round(toUsd(p.priceUsd) * 100) / 100,
      tagline: p.tagline,
      description: p.description ?? '',
      colorName: p.colorName,
      colorSwatch: p.colorSwatch,
      colorFamily: p.colorFamily,
      images: p.images && p.images.length ? p.images : p.image ? [p.image] : [],
    });
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const cancelEdit = () => {
    setEditingId(null);
    setForm({ ...EMPTY });
  };

  const remove = (id: string) => {
    removeCustomProduct(id);
    if (editingId === id) cancelEdit();
    setSelected((prev) => {
      const next = new Set(prev);
      next.delete(id);
      return next;
    });
    setItems(getRawCustomProducts());
    setCats(getAllCategories());
  };

  const toggleSelect = (id: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const allSelected = items.length > 0 && selected.size === items.length;
  const toggleAll = () =>
    setSelected(allSelected ? new Set() : new Set(items.map((p) => p.id)));

  const removeSelected = () => {
    if (selected.size === 0) return;
    if (editingId && selected.has(editingId)) cancelEdit();
    selected.forEach((id) => removeCustomProduct(id));
    setSelected(new Set());
    setItems(getRawCustomProducts());
    setCats(getAllCategories());
  };

  return (
    <div className="rise mx-auto max-w-[1100px]">
      <div>
        <h1 className="display text-4xl text-[#1a1714] sm:text-5xl">Products</h1>
        <p className="mt-1 text-sm text-stone-500">
          Add a garment, upload one or more photos and choose (or create) its category — it appears on
          the storefront and in the shop filters straight away. Stored on this device.
        </p>
        <DataSource className="mt-4" data="adminProducts" method={{ rule: 'entered by hand' }} />
      </div>

      <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        {/* Add form */}
        <form onSubmit={submit} className="border bg-white p-6 hairline">
          <div className="flex items-center justify-between">
            <p className="flex items-center gap-2 text-sm font-semibold text-[#1a1714]">
              {editingId ? <Pencil className="h-4 w-4 text-[#1a1714]" /> : <PackagePlus className="h-4 w-4 text-[#1a1714]" />}
              {editingId ? 'Edit product' : 'New product'}
            </p>
            {editingId && (
              <button type="button" onClick={cancelEdit} className="text-xs text-stone-500 hover:text-[#1a1714]">
                Cancel
              </button>
            )}
          </div>

          <div className="mt-5 space-y-4">
            <Field label="Name">
              <input
                value={form.name}
                onChange={(e) => set('name', e.target.value)}
                placeholder="e.g. Linen Camp Shirt"
                className="w-full border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
              />
            </Field>

            <div className="grid grid-cols-2 gap-4">
              <Field label="Category">
                <select
                  value={form.category}
                  onChange={(e) => set('category', e.target.value as Category)}
                  className="w-full border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
                >
                  {cats.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                  <option value={NEW_CAT}>+ New category…</option>
                </select>
              </Field>
              <Field label="Audience">
                <select
                  value={form.gender}
                  onChange={(e) => set('gender', e.target.value as RawCustomProduct['gender'])}
                  className="w-full border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
                >
                  {GENDERS.map((g) => (
                    <option key={g} value={g}>{g}</option>
                  ))}
                </select>
              </Field>
            </div>

            {addingNewCat && (
              <Field label="New category name">
                <input
                  value={form.customCategory}
                  onChange={(e) => set('customCategory', e.target.value)}
                  placeholder="e.g. Footwear, Kids, Activewear"
                  autoFocus
                  className="w-full border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
                />
              </Field>
            )}

            <div className="grid grid-cols-2 gap-4">
              <Field label="Price (USD)">
                <input
                  type="number"
                  min={1}
                  value={form.priceUsd}
                  onChange={(e) => set('priceUsd', Number(e.target.value))}
                  className="w-full border bg-white px-3 py-2 text-sm tabular-nums hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
                />
              </Field>
              <Field label="Colour family">
                <select
                  value={form.colorFamily}
                  onChange={(e) => set('colorFamily', e.target.value as RawCustomProduct['colorFamily'])}
                  className="w-full border bg-white px-3 py-2 text-sm capitalize hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
                >
                  {FAMILIES.map((f) => (
                    <option key={f} value={f} className="capitalize">{f}</option>
                  ))}
                </select>
              </Field>
            </div>

            <Field label="Tagline">
              <input
                value={form.tagline}
                onChange={(e) => set('tagline', e.target.value)}
                placeholder="e.g. Relaxed natural-linen shirt"
                className="w-full border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
              />
            </Field>

            <Field label="Description (optional)">
              <textarea
                value={form.description}
                onChange={(e) => set('description', e.target.value)}
                rows={2}
                className="w-full resize-none border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
              />
            </Field>

            <div className="grid grid-cols-[1fr_auto] items-end gap-4">
              <Field label="Colour name">
                <input
                  value={form.colorName}
                  onChange={(e) => set('colorName', e.target.value)}
                  className="w-full border bg-white px-3 py-2 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
                />
              </Field>
              <div>
                <label className="eyebrow mb-2 block text-stone-500">Swatch</label>
                <input
                  type="color"
                  aria-label="Colour swatch"
                  value={form.colorSwatch}
                  onChange={(e) => set('colorSwatch', e.target.value)}
                  className="h-10 w-16 cursor-pointer border bg-white hairline"
                />
              </div>
            </div>

            <Field label={`Product images (optional) — ${form.images.length} added`}>
              {form.images.length > 0 && (
                <div className="mb-2 flex flex-wrap gap-2">
                  {form.images.map((src, i) => (
                    <div key={i} className="relative">
                      <img src={src} alt={`Upload ${i + 1}`} className="h-16 w-14 rounded-sm object-cover ring-1 ring-black/10" />
                      <button
                        type="button"
                        onClick={() => removeImageAt(i)}
                        aria-label={`Remove image ${i + 1}`}
                        className="absolute -right-1.5 -top-1.5 flex h-5 w-5 items-center justify-center rounded-full bg-[#1a1714] text-[#ffffff]"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
              <label className="flex cursor-pointer items-center justify-center gap-2 border border-dashed bg-white px-3 py-3 text-xs text-stone-500 hairline hover:border-[#1a1714]">
                <ImagePlus className="h-4 w-4" /> {form.images.length > 0 ? 'Add more photos' : 'Upload photo(s)'}
                <input
                  type="file"
                  accept="image/*"
                  multiple
                  className="hidden"
                  onChange={(e) => onFiles(e.target.files)}
                />
              </label>
              {imgError && <p className="mt-1 text-xs text-[#a4524a]">{imgError}</p>}
            </Field>
          </div>

          <button
            type="submit"
            disabled={!canSubmit}
            className="mt-6 flex w-full items-center justify-center gap-2 bg-[#1a1714] py-3 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:opacity-50"
          >
            {added ? (
              <><Check className="h-4 w-4" /> Saved — live on the site</>
            ) : editingId ? (
              <><Pencil className="h-4 w-4" /> Save changes</>
            ) : (
              <><PackagePlus className="h-4 w-4" /> Add to catalogue</>
            )}
          </button>
        </form>

        {/* Live preview + list */}
        <div>
          <p className="text-sm font-semibold text-[#1a1714]">Preview</p>
          <div className="mt-3 border bg-white p-5 hairline">
            <div
              className="relative flex aspect-[4/5] max-h-64 items-center justify-center overflow-hidden rounded-sm"
              style={{ background: `linear-gradient(145deg,#f5f5f5,#e5e5e5 55%,${form.colorSwatch} 150%)` }}
            >
              {form.images[0] ? (
                <img src={form.images[0]} alt={form.name || 'Product preview'} className="h-full w-full object-cover" />
              ) : (
                <div className="text-center">
                  <p className="eyebrow text-stone-500">{resolvedCategory || 'Category'}</p>
                  <p className="display text-2xl text-[#1a1714]">{form.name || 'Product name'}</p>
                  <span className="mt-2 inline-block h-4 w-4 rounded-full ring-1 ring-black/10" style={{ backgroundColor: form.colorSwatch }} />
                </div>
              )}
              {form.images.length > 1 && (
                <span className="absolute bottom-2 right-2 rounded-full bg-[#1a1714]/80 px-2 py-0.5 text-[0.6rem] font-medium text-[#ffffff]">
                  +{form.images.length - 1} more
                </span>
              )}
            </div>
            <div className="mt-3 flex items-center justify-between">
              <span className="text-sm text-stone-500">{form.tagline || 'Tagline'}</span>
              <span className="text-sm tabular-nums text-[#1a1714]">{money(fromUsd(form.priceUsd || 0))}</span>
            </div>
          </div>

          <div className="mt-6 flex flex-wrap items-center justify-between gap-2">
            <p className="text-sm font-semibold text-[#1a1714]">
              Added products ({items.length})
            </p>
            {items.length > 0 && (
              <div className="flex items-center gap-3">
                <label className="flex items-center gap-1.5 text-xs text-stone-500">
                  <input
                    type="checkbox"
                    checked={allSelected}
                    onChange={toggleAll}
                    className="h-3.5 w-3.5 accent-[#1a1714]"
                  />
                  Select all
                </label>
                <button
                  type="button"
                  onClick={removeSelected}
                  disabled={selected.size === 0}
                  className="flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium text-[#1a1714] transition-colors hairline hover:bg-[#f1f1f1] disabled:cursor-not-allowed disabled:text-stone-300 disabled:hover:bg-transparent"
                >
                  <Trash2 className="h-3.5 w-3.5" /> Delete selected ({selected.size})
                </button>
              </div>
            )}
          </div>
          <div className="mt-3 space-y-2">
            {items.length === 0 && (
              <p className="text-sm text-stone-500">None yet — add one and it shows on the main site.</p>
            )}
            {items.map((p) => {
              const thumb = (p.images && p.images[0]) || p.image;
              return (
                <div
                  key={p.id}
                  className={`flex items-center gap-3 border bg-white p-3 hairline ${
                    selected.has(p.id) ? 'ring-1 ring-[#1a1714]' : ''
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={selected.has(p.id)}
                    onChange={() => toggleSelect(p.id)}
                    aria-label={`Select ${p.name}`}
                    className="h-4 w-4 shrink-0 accent-[#1a1714]"
                  />
                  {thumb ? (
                    <img src={thumb} alt={p.name} className="h-9 w-9 shrink-0 rounded-sm object-cover ring-1 ring-black/10" />
                  ) : (
                    <span className="h-9 w-9 shrink-0 rounded-sm ring-1 ring-black/10" style={{ backgroundColor: p.colorSwatch }} />
                  )}
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-medium text-[#1a1714]">{p.name}</p>
                    <p className="text-xs text-stone-500">
                      {p.category} · {money(p.priceUsd)}
                      {p.images && p.images.length > 1 ? ` · ${p.images.length} photos` : ''}
                    </p>
                  </div>
                  <Link
                    to={`/product/${p.id}`}
                    aria-label={`View ${p.name} on the storefront`}
                    className="flex items-center gap-1 text-xs text-[#1a1714] hover:underline"
                  >
                    <ExternalLink className="h-3.5 w-3.5" /> View
                  </Link>
                  <button
                    type="button"
                    onClick={() => startEdit(p)}
                    aria-label={`Edit ${p.name}`}
                    className="flex h-8 w-8 items-center justify-center text-stone-400 hover:text-[#1a1714]"
                  >
                    <Pencil className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => remove(p.id)}
                    aria-label={`Remove ${p.name}`}
                    className="flex h-8 w-8 items-center justify-center text-stone-400 hover:text-[#1a1714]"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <label className="eyebrow mb-2 block text-stone-500">{label}</label>
      {children}
    </div>
  );
}
