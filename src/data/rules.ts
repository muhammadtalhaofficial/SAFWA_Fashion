// Inventory business rules shared by the admin console and the demand model.
// These thresholds drive the Reorder / Markdown / Hold signals.

import type { AlertAction } from '../api/safwa';
import type { Product } from './products';

export const RULES = {
  /** Sell-through at or above this → Reorder (strong demand, low stock). */
  reorderAt: 0.8,
  /** Sell-through at or below this → Markdown (slow mover / overstock). */
  markdownAt: 0.4,
};

export function sellThrough(product: Pick<Product, 'unitsSold' | 'onHand'>): number {
  const produced = product.unitsSold + product.onHand;
  return produced ? product.unitsSold / produced : 0;
}

export function classify(st: number): AlertAction {
  if (st >= RULES.reorderAt) return 'Reorder';
  if (st <= RULES.markdownAt) return 'Markdown';
  return 'Hold';
}
