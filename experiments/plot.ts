// Draws the figures in docs/experiments.md from experiments/results.
import { readFileSync, writeFileSync } from "node:fs";

const read = <T>(name: string): T[] => JSON.parse(readFileSync(new URL(`results/${name}.json`, import.meta.url), "utf8"));
const [INK, MUTED, LINE, PAGE, WARM, COOL] = ["#14191a", "#5b6668", "#dfe4e3", "#ffffff", "#c8402a", "#0b7f96"];
const [W, H, LEFT, TOP, BOTTOM] = [400, 270, 46, 44, 40];

interface Series {
  color: string;
  label: string;
  /** Where along the x axis to write the label, and how far above the line. */
  at: number;
  lift: number;
  points: [x: number, y: number][];
  dots?: boolean;
}

/** A panel with straight axes. `x` maps to 0..1, `y` runs from 0 to `top`. */
function panel(offset: number, options: {
  title: string; top: number; ticks: number[]; show(y: number): string;
  x(v: number): number; marks: number[]; axis: string; series: Series[];
}): string {
  const { top, x, series } = options;
  const px = (v: number): number => LEFT + x(v) * (W - LEFT - 22);
  const py = (v: number): number => H - BOTTOM - (v / top) * (H - TOP - BOTTOM);
  const text = (tx: number, ty: number, s: string, extra = `fill="${MUTED}"`): string =>
    `<text x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" ${extra}>${s}</text>`;
  return `<g transform="translate(${offset} 0)">${[
    text(0, 18, options.title, `fill="${INK}" font-weight="600" font-size="14"`),
    ...options.ticks.map((t) =>
      `<path d="M${LEFT} ${py(t)}H${W - 22}" stroke="${LINE}"/>${text(LEFT - 8, py(t) + 4, options.show(t), `fill="${MUTED}" text-anchor="end"`)}`),
    ...options.marks.map((m) => text(px(m), H - BOTTOM + 18, String(m), `fill="${MUTED}" text-anchor="middle"`)),
    text(px(options.marks.at(-1)!), H - 4, options.axis, `fill="${MUTED}" text-anchor="end"`),
    ...series.map((s) => {
      const line = s.dots
        ? s.points.map(([a, b]) => `<circle cx="${px(a).toFixed(1)}" cy="${py(b).toFixed(1)}" r="4" fill="${s.color}" fill-opacity="0.75"/>`).join("")
        : `<path d="M${s.points.map(([a, b]) => `${px(a).toFixed(1)} ${py(b).toFixed(1)}`).join("L")}" fill="none" stroke="${s.color}" stroke-width="1.6" stroke-opacity="0.8"/>`;
      if (!s.label) return line;
      const near = s.points.reduce((best, p) => (Math.abs(p[0] - s.at) < Math.abs(best[0] - s.at) ? p : best));
      return line + text(px(near[0]), py(near[1]) - s.lift, s.label, `fill="${s.color}" font-weight="600" text-anchor="middle"`);
    }),
  ].join("\n")}</g>`;
}

function figure(name: string, about: string, panels: string[]): void {
  const width = panels.length * (W + 30) + 10;
  writeFileSync(
    new URL(`../docs/images/${name}.svg`, import.meta.url),
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-16 -8 ${width + 16} ${H + 16}" width="${width + 16}" font-family="system-ui, sans-serif" font-size="12" role="img"><title>${about}</title><rect x="-16" y="-8" width="${width + 16}" height="${H + 16}" fill="${PAGE}"/>\n${panels.join("\n")}\n</svg>\n`,
  );
}

const flow = read<{ width: number; target: string; loss: number; recognised: number }>("flow-target");
const sides = (key: "loss" | "recognised", at: number, lifts: [number, number]): Series[] =>
  (["picture", "direction"] as const).map((target, i) => ({
    color: [WARM, COOL][i]!, label: `predicts the ${target}`, at, lift: lifts[i]!, dots: true,
    points: flow.filter((r) => r.target === target).map((r) => [r.width, r[key]]),
  }));
const widths = { x: (w: number): number => 0.06 + (Math.log2(w / 32) / 3) * 0.88, marks: [32, 64, 128, 256], axis: "width of the network" };
figure("flow-target", "Loss and readability by network width, for predicting the picture and the direction", [
  panel(0, { ...widths, title: "Loss on unseen digits", top: 1.2, ticks: [0, 0.4, 0.8, 1.2], show: String, series: sides("loss", 64, [-24, 14]) }),
  panel(W + 30, { ...widths, title: "Written digits that read as asked", top: 1, ticks: [0, 0.25, 0.5, 0.75, 1], show: (v) => `${v * 100}%`, series: sides("recognised", 64, [18, -28]) }),
]);

const lookup = read<{ layers: number; seed: number; curve: { step: number; loss: number; lookup: number }[] }>("induction");
const curves = (key: "loss" | "lookup", lifts: [number, number]): Series[] =>
  lookup.map((r) => ({
    color: r.layers === 2 ? WARM : COOL, at: 1500, lift: lifts[r.layers - 1]!,
    label: r.seed === 1 ? (r.layers === 2 ? "two layers" : "one layer") : "",
    points: r.curve.map((c) => [c.step, c[key]]),
  }));
const steps = { x: (s: number): number => s / 3000, marks: [0, 1000, 2000, 3000], axis: "training steps" };
figure("induction", "Loss and attention during training, for transformers with one layer and with two", [
  panel(0, { ...steps, title: "Surprise at the repeated part", top: 4, ticks: [0, 1, 2, 3, 4], show: String, series: curves("loss", [12, 26]) }),
  panel(W + 30, { ...steps, title: "Attention to what came next last time", top: 1, ticks: [0, 0.25, 0.5, 0.75, 1], show: (v) => `${v * 100}%`, series: curves("lookup", [12, 16]) }),
]);

type Right = { seen: number; unseen: number };
const grokking = read<{ decay: number; seed: number; all: Right; clocks: Right; rest: Right; curve: { step: number; unseen: number }[] }>("grokking");
// One hue, darker for a stronger pull.
const shades: Record<number, string> = { 0: "#8a9496", 0.5: "#e3a493", 1: "#d97c65", 2: "#c8402a", 3: "#7d2214" };
/** Where to write each pull, as the lowest free height in percent. The curves are too close for labels of their own. */
const written: Record<number, number> = { 3: 58, 2: 51, 1: 44, 0.5: 37, 0: 4 };
const parts = (key: "all" | "clocks" | "rest", color: string, label: string, lift: number, shift: number): Series => ({
  color, label, at: 2, lift, dots: true, points: grokking.map((r) => [r.decay + shift, r[key].unseen]),
});
figure("grokking", "Right answers on sums never practised, during training and with parts of the network's numbers removed", [
  panel(0, {
    x: (s) => s / 2000, marks: [0, 500, 1000, 1500, 2000], axis: "training steps",
    title: "Right on sums never practised", top: 100, ticks: [0, 25, 50, 75, 100], show: (v) => `${v}%`,
    series: grokking.map((r) => ({
      color: shades[r.decay]!, at: 1600, label: r.seed === 1 ? `pull ${r.decay}` : "",
      lift: ((written[r.decay]! - r.curve.find((c) => c.step === 1600)!.unseen) / 100) * (H - TOP - BOTTOM), points: r.curve.map((c) => [c.step, c.unseen]),
    })),
  }),
  panel(W + 30, {
    x: (d) => 0.06 + (d / 3) * 0.88, marks: [0, 1, 2, 3], axis: "pull towards zero",
    title: "The same after training, by what it may use", top: 1, ticks: [0, 0.25, 0.5, 0.75, 1], show: (v) => `${v * 100}%`,
    series: [parts("all", INK, "everything", -34, -0.05), parts("clocks", WARM, "six circles", -48, 0.05), parts("rest", COOL, "all but the circles", 14, 0)],
  }),
]);
