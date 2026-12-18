/** Minimal linear scales and tick generation — enough for the charts here, no plotting library. */

export interface Scale {
  (value: number): number;
  domain: [number, number];
  range: [number, number];
  invert(pixel: number): number;
}

export function linearScale(domain: [number, number], range: [number, number]): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  const fn = ((value: number) => r0 + ((value - d0) / span) * (r1 - r0)) as Scale;
  fn.domain = domain;
  fn.range = range;
  fn.invert = (pixel: number) => d0 + ((pixel - r0) / (r1 - r0 || 1)) * span;
  return fn;
}

/** "Nice" round ticks, at most `count` of them. */
export function ticks(min: number, max: number, count = 5): number[] {
  if (!isFinite(min) || !isFinite(max)) {
    return [];
  }
  if (min === max) {
    return [min];
  }
  const rawStep = (max - min) / Math.max(1, count);
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const normalized = rawStep / magnitude;
  const step = (normalized >= 5 ? 5 : normalized >= 2 ? 2 : 1) * magnitude;
  const out: number[] = [];
  for (let t = Math.ceil(min / step) * step; t <= max + step * 1e-9; t += step) {
    out.push(Math.abs(t) < step * 1e-9 ? 0 : t);
  }
  return out;
}

/** Pad a data extent so marks do not sit on the frame. */
export function paddedExtent(values: number[], pad = 0.05): [number, number] {
  const finite = values.filter((v) => isFinite(v));
  if (!finite.length) {
    return [0, 1];
  }
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  if (min === max) {
    const delta = Math.abs(min) * 0.1 || 1;
    return [min - delta, max + delta];
  }
  const margin = (max - min) * pad;
  return [min - margin, max + margin];
}

/** Axis labels: full numbers under 10,000, compact above, one style per axis.
 *
 * The number of decimals comes from the span, not from each value's own magnitude: a narrow
 * window high up the axis (val_loss 1.26 to 1.31) still needs labels that differ from each other.
 */
export function formatTick(value: number, domainSpan: number): string {
  const abs = Math.abs(value);
  if (abs >= 10000) {
    return `${(value / 1000).toFixed(0)}K`;
  }
  const step = Math.abs(domainSpan) / 5 || 1;
  const decimals = Math.min(10, Math.max(0, Math.ceil(-Math.log10(step)) + 1));
  const text = value.toFixed(decimals);
  return decimals ? text.replace(/\.?0+$/, '') || '0' : text;
}

export function formatValue(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !isFinite(value)) {
    return '—';
  }
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 1e-3 || abs >= 1e5)) {
    return value.toExponential(2);
  }
  return Number(value.toFixed(digits)).toString();
}
