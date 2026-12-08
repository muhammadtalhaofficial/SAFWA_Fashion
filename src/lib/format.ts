/**
 * Money display. The catalogue, orders and backend keep amounts in Pakistani rupees
 * (the Outfitters feed's currency); everything is shown to shoppers and admins in
 * US dollars, converted at this one fixed rate.
 */
export const PKR_PER_USD = 280;

/** Rupees (stored) to dollars (shown). */
export const toUsd = (pkrValue: number): number => pkrValue / PKR_PER_USD;

/** Dollars (typed by an admin) to rupees (stored). */
export const fromUsd = (usdValue: number): number => Math.round(usdValue * PKR_PER_USD);

const USD = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** A stored rupee amount shown in dollars: "$49.96". */
export function money(pkrValue: number): string {
  return USD.format(toUsd(pkrValue));
}

/** Large stored rupee amounts shown compactly in dollars: "$1.2m", "$85k". */
export function compactMoney(pkrValue: number): string {
  const v = toUsd(pkrValue);
  if (v >= 1_000_000) return `$${(v / 1_000_000).toFixed(1)}m`;
  if (v >= 1_000) return `$${(v / 1_000).toFixed(0)}k`;
  return `$${v.toFixed(0)}`;
}

export function compactNum(value: number): string {
  return new Intl.NumberFormat('en-US').format(value);
}
