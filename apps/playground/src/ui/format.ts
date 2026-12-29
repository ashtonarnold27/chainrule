/** Minus signs and thousands separators as in print. */
export const number = (x: number, digits = 2): string =>
  Number.isNaN(x) ? "–" : !Number.isFinite(x) ? (x > 0 ? "∞" : "−∞") : x.toFixed(digits).replace(/^-(?=0?\.?0*$)/, "").replace("-", "−");

/** Three significant digits, switching to powers of ten where they are shorter. */
export function compact(x: number): string {
  if (!Number.isFinite(x)) return number(x);
  const size = Math.abs(x);
  if (size !== 0 && (size >= 1e5 || size < 1e-3)) {
    const [m, e] = x.toExponential(1).split("e") as [string, string];
    return `${m}e${Number(e)}`.replaceAll("-", "−");
  }
  return String(Number(x.toPrecision(3))).replace("-", "−");
}

export const count = (n: number): string => n.toLocaleString("en-US");
/** Whole percents, except that 100% is kept for exactly everything. */
export function percent(x: number): string {
  if (Number.isNaN(x)) return "–";
  return x > 0.99 && x < 1 ? `${(Math.floor(x * 1000) / 10).toFixed(1)}%` : `${Math.round(x * 100)}%`;
}

/** Round numbers that cover the range in three to six steps. */
export function ticks(max: number): number[] {
  if (!(max > 0) || !Number.isFinite(max)) return [0, 1];
  const rough = max / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].find((m) => m * power >= rough)! * power;
  return Array.from({ length: Math.ceil(max / step - 1e-9) + 1 }, (_, i) => i * step);
}
