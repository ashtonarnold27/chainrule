import { Random } from "chainrule";

/** Points in the square from -1 to 1, each belonging to one of two classes. */
export interface Points {
  /** x and y, alternating. */
  xy: Float32Array;
  /** 1 or 0. */
  label: Float32Array;
}

export type DatasetName = "spirals" | "moons" | "rings" | "checks";

export const DATASETS: { name: DatasetName; title: string }[] = [
  { name: "spirals", title: "Spirals" },
  { name: "moons", title: "Moons" },
  { name: "rings", title: "Rings" },
  { name: "checks", title: "Checks" },
];

type Sampler = (label: number, rng: Random) => [number, number];

const samplers: Record<DatasetName, Sampler> = {
  spirals(label, rng) {
    // The square root spreads the points evenly along the arm instead of crowding the centre.
    const t = 0.08 + 0.87 * Math.sqrt(rng.next());
    const angle = 1.6 * 2 * Math.PI * t + label * Math.PI;
    return [t * Math.cos(angle), t * Math.sin(angle)];
  },
  moons(label, rng) {
    const angle = Math.PI * rng.next();
    return label
      ? [0.55 * Math.cos(angle) - 0.27, 0.6 * Math.sin(angle) - 0.18]
      : [0.55 * Math.cos(angle) + 0.27, 0.18 - 0.6 * Math.sin(angle)];
  },
  rings(label, rng) {
    const angle = 2 * Math.PI * rng.next();
    const r = label ? 0.42 * Math.sqrt(rng.next()) : rng.uniform(0.64, 0.88);
    return [r * Math.cos(angle), r * Math.sin(angle)];
  },
  checks(label, rng) {
    for (;;) {
      const [x, y] = [rng.uniform(-0.92, 0.92), rng.uniform(-0.92, 0.92)];
      if (Math.min(Math.abs(x), Math.abs(y)) > 0.05 && Number(x * y > 0) === label) return [x, y];
    }
  },
};

/** `noise` is how far a point may be knocked off its shape. */
export function sample(name: DatasetName, count: number, noise: number, rng: Random): Points {
  const xy = new Float32Array(count * 2);
  const label = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    label[i] = i % 2;
    const [x, y] = samplers[name](i % 2, rng);
    xy[2 * i] = x + noise * rng.normal();
    xy[2 * i + 1] = y + noise * rng.normal();
  }
  return { xy, label };
}
