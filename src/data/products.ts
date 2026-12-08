// SAFWA catalogue — imported from the Outfitters (outfitters.com.pk) public
// product feed by scripts/import_outfitters.py: real names, PKR prices, colours,
// sizes and per-colour photography. Every product also carries the structured
// attributes the ML layer consumes (size chart, colour family, category).
// Product data and imagery belong to Outfitters; used for academic demonstration.

import { getRawCustomProducts } from '../lib/customProducts';
import imported from './outfitters.json';

/** Letter sizes for garments, waist sizes ("30") for jeans, EU sizes for shoes, "FREE" for accessories. */
export type Size = string;
export const SIZES: Size[] = ['XS', 'S', 'M', 'L', 'XL', 'XXL'];

export type Category = string;

export const CATEGORIES: Category[] = [
  'Outerwear',
  'Sweatshirts',
  'Sweaters',
  'Shirts',
  'Polos',
  'T-Shirts',
  'Jeans',
  'Trousers',
  'Shorts',
  'Dresses',
  'Skirts',
  'Activewear',
  'Footwear',
  'Accessories',
];

export interface ColorOption {
  name: string;
  /** Hex swatch used across the UI and colour-matching engine. */
  swatch: string;
  /** Broad colour family used by the matching model. */
  family: 'neutral' | 'warm' | 'cool' | 'dark' | 'bright';
  /** Photos of this colourway (selecting the swatch swaps the gallery). */
  images?: string[];
  /** Whether any size of this colourway is in stock (from the live feed). */
  available?: boolean;
  /** Sizes of this colourway currently in stock. */
  sizesInStock?: string[];
}

/** Body measurement range (cm) recommended for a given garment size. */
export interface SizeRange {
  size: Size;
  chest: [number, number];
  waist: [number, number];
  hips: [number, number];
  /** True if this size is currently in stock. */
  inStock: boolean;
}

export interface Product {
  id: string;
  name: string;
  category: Category;
  gender: 'Women' | 'Men' | 'Unisex';
  /** Price in the store currency (PKR). Field name kept for API compatibility. */
  priceUsd: number;
  /** Original price when the item is on sale (shown struck-through); omit if not on sale. */
  compareAtPrice?: number;
  /** Short editorial subtitle. */
  tagline: string;
  description: string;
  rating: number;
  reviewCount: number;
  /** Real photography when available; null renders a styled studio tile. */
  images: string[];
  colors: ColorOption[];
  materials: string[];
  /** Per-size body chart powering the AI Size Advisor. */
  sizeChart: SizeRange[];
  /** Whether this product is shown in primary grids (real photography). */
  featured: boolean;
  isNew?: boolean;
  /** Units sold this season — feeds the demand dashboard. */
  unitsSold: number;
  /** On-hand inventory — feeds reorder / markdown alerts. */
  onHand: number;
  /** False for footwear/accessories, where the body-measurement Size Advisor doesn't apply. */
  advisor?: boolean;
  /** Original listing on outfitters.com.pk. */
  source?: string;
}

/** Standard letter-size body chart (cm) — used for admin-added products. */
const STANDARD_CHART = (): SizeRange[] => [
  { size: 'XS', chest: [86, 91], waist: [71, 76], hips: [88, 93], inStock: true },
  { size: 'S', chest: [91, 96], waist: [76, 81], hips: [93, 98], inStock: true },
  { size: 'M', chest: [96, 101], waist: [81, 86], hips: [98, 102], inStock: true },
  { size: 'L', chest: [101, 106], waist: [87, 92], hips: [102, 107], inStock: true },
  { size: 'XL', chest: [106, 112], waist: [92, 98], hips: [107, 113], inStock: true },
];

type ImportedProduct = Omit<Product, 'compareAtPrice' | 'sizeChart'> & {
  compareAtPrice: number | null;
  sizeChart: { size: string; chest: number[]; waist: number[]; hips: number[]; inStock: boolean }[];
};

export const PRODUCTS: Product[] = (imported as unknown as ImportedProduct[]).map((p) => ({
  ...p,
  compareAtPrice: p.compareAtPrice ?? undefined,
  sizeChart: p.sizeChart.map((r) => ({
    ...r,
    chest: [r.chest[0], r.chest[1]] as [number, number],
    waist: [r.waist[0], r.waist[1]] as [number, number],
    hips: [r.hips[0], r.hips[1]] as [number, number],
  })),
}));

/** Photos for a colourway, falling back to the product's main images. */
export function imagesFor(product: Product, colorName?: string): string[] {
  const c = product.colors.find((x) => x.name === colorName);
  return c?.images?.length ? c.images : product.images;
}

/** Hydrate an admin-added raw record into a full catalogue Product. */
function hydrateCustom(r: import('../lib/customProducts').RawCustomProduct): Product {
  return {
    id: r.id,
    name: r.name,
    category: r.category,
    gender: r.gender,
    priceUsd: r.priceUsd,
    tagline: r.tagline,
    description: r.description || r.tagline,
    rating: 4.5,
    reviewCount: 0,
    images: (r.images && r.images.length ? r.images : r.image ? [r.image] : []).filter(Boolean),
    colors: [{ name: r.colorName, swatch: r.colorSwatch, family: r.colorFamily }],
    materials: ['Added via admin'],
    sizeChart: STANDARD_CHART(),
    featured: false,
    isNew: true,
    unitsSold: 0,
    onHand: 100,
  };
}

/** Admin-added products (client-side), hydrated into full Products. */
export function getCustomProducts(): Product[] {
  return getRawCustomProducts().map(hydrateCustom);
}

/** Static catalogue + any admin-added products. */
export function getAllProducts(): Product[] {
  return [...getCustomProducts(), ...PRODUCTS];
}

export function getProduct(id: string): Product | undefined {
  return getAllProducts().find((p) => p.id === id);
}

/** All categories to show in filters: the built-in ones plus any the admin introduced. */
export function getAllCategories(): Category[] {
  const seen = new Set<string>(CATEGORIES);
  const extra: Category[] = [];
  for (const p of getCustomProducts()) {
    if (p.category && !seen.has(p.category)) {
      seen.add(p.category);
      extra.push(p.category);
    }
  }
  return [...CATEGORIES, ...extra];
}
