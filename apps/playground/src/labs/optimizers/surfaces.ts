import { full, grad, hessian, tensor, type Tensor } from "chainrule";

/** A landscape over two numbers, written with the library so that its slopes come for free. */
export interface Surface {
  id: string;
  title: string;
  note: string;
  f(x: Tensor, y: Tensor): Tensor;
  /** The part to show: left, right, bottom, top. */
  view: [number, number, number, number];
  start: [number, number];
  /** Learning rates that show each optimizer at its best without making it diverge. */
  rates: { sgd: number; momentum: number; rmsprop: number; adam: number };
}

export const SURFACES: Surface[] = [
  {
    id: "ravine",
    title: "Ravine",
    note: "Thirty times steeper across than along. Plain descent zigzags between the walls while the others learn to walk down the middle.",
    f: (x, y) => x.square().mul(0.05).add(y.square().mul(1.5)),
    view: [-10, 4, -3.5, 3.5],
    start: [-9, 2.6],
    rates: { sgd: 0.6, momentum: 0.06, rmsprop: 0.12, adam: 0.3 },
  },
  {
    id: "banana",
    title: "Curved valley",
    note: "Rosenbrock's function, a classic test since 1960. Finding the valley is easy. Following its bend to the end is not.",
    f: (x, y) => x.neg().add(1).square().add(y.sub(x.square()).square().mul(20)).mul(0.1),
    view: [-2, 2, -1, 3],
    start: [-1.6, 0.2],
    rates: { sgd: 0.04, momentum: 0.012, rmsprop: 0.02, adam: 0.06 },
  },
  {
    id: "saddle",
    title: "Saddle",
    note: "Flat at the centre, yet not a minimum: it falls away to both sides. Newton's method only looks for a flat place, so it walks right into the trap.",
    f: (x, y) => x.square().mul(0.5).sub(y.square().mul(0.5)).add(y.pow(4).mul(0.08)),
    view: [-3, 3, -3, 3],
    start: [-2.6, 0.02],
    rates: { sgd: 0.08, momentum: 0.03, rmsprop: 0.03, adam: 0.08 },
  },
  {
    id: "wells",
    title: "Four wells",
    note: "Himmelblau's function has four equally good minima. Where you land depends on where you start and how you walk. Try a few starting points.",
    f: (x, y) => x.square().add(y).sub(11).square().add(x.add(y.square()).sub(7).square()).mul(0.02),
    view: [-5.5, 5.5, -5.5, 5.5],
    start: [-0.6, -0.8],
    rates: { sgd: 0.25, momentum: 0.05, rmsprop: 0.05, adam: 0.15 },
  },
];

/** Reads both coordinates out of one tensor of shape [2], which is what the optimizers move. */
export const at = (s: Surface, p: Tensor): Tensor => s.f(p.slice(0, 0, 1), p.slice(0, 1, 2)).sum();

/** Heights on a grid of `columns` x `rows`, top row first, all in one pass through the library. */
export function heights(s: Surface, columns: number, rows: number): Float32Array {
  const [left, right, bottom, top] = s.view;
  const [x, y] = [full([rows, columns], 0), full([rows, columns], 0)];
  for (let r = 0, i = 0; r < rows; r++) {
    for (let c = 0; c < columns; c++, i++) {
      x.data[i] = left + ((c + 0.5) / columns) * (right - left);
      y.data[i] = top - ((r + 0.5) / rows) * (top - bottom);
    }
  }
  return s.f(x, y).data as Float32Array;
}

export interface Curvature {
  height: number;
  slope: [number, number];
  /** Second derivatives along the most and least curved directions, larger first. */
  bends: [number, number];
  /** The direction of the first bend, in radians. */
  angle: number;
}

/** Slope and curvature at a point, from first and second derivatives. */
export function curvature(s: Surface, px: number, py: number): Curvature {
  const p = tensor([px, py], { dtype: "f64" }).track();
  const height = at(s, p);
  const [g] = grad(height, [p]);
  const [a, b, , d] = hessian((q) => at(s, q), p).data as unknown as [number, number, number, number];
  // Eigenvalues of a symmetric 2 x 2 matrix have a closed form.
  const centre = (a + d) / 2;
  const radius = Math.hypot((a - d) / 2, b);
  return {
    height: height.item(),
    slope: [g!.data[0]!, g!.data[1]!],
    bends: [centre + radius, centre - radius],
    angle: Math.atan2(2 * b, a - d) / 2,
  };
}
