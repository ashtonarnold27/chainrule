import { Adam, hessian, RMSProp, SGD, tensor, type Optimizer, type Tensor } from "chainrule";
import { at, type Surface } from "./surfaces.ts";

export type RacerId = "sgd" | "momentum" | "rmsprop" | "adam" | "newton";

export interface Racer {
  id: RacerId;
  /** x and y of every point visited. */
  path: number[];
  height: number;
}

export const RACERS: { id: RacerId; title: string; idea: string }[] = [
  { id: "sgd", title: "Plain descent", idea: "Steps straight downhill." },
  { id: "momentum", title: "Momentum", idea: "Rolls like a ball and builds up speed." },
  { id: "rmsprop", title: "RMSProp", idea: "Takes smaller steps where slopes have been steep." },
  { id: "adam", title: "Adam", idea: "Combines the two. The usual choice." },
  { id: "newton", title: "Newton", idea: "Uses curvature to jump to where the slope would be zero." },
];

/** Newton's method: solve H d = g and step by -d. Exact for a bowl, unwise elsewhere. */
function newtonStep(s: Surface, p: Tensor): void {
  const [gx, gy] = p.grad!.data as unknown as [number, number];
  const [a, b, c, d] = hessian((q) => at(s, q), p).data as unknown as [number, number, number, number];
  const determinant = a * d - b * c;
  if (Math.abs(determinant) < 1e-9) return;
  p.data[0]! -= (d * gx - b * gy) / determinant;
  p.data[1]! -= (a * gy - c * gx) / determinant;
}

/** All optimizers, from the same start, on the same surface. */
export class Race {
  readonly racers: Racer[];
  steps = 0;
  readonly #surface: Surface;
  readonly #runners: { point: Tensor; optimizer: Optimizer | null }[];

  /** `speed` multiplies every learning rate. */
  constructor(surface: Surface, start: readonly [number, number], speed = 1) {
    this.#surface = surface;
    const { rates } = surface;
    this.#runners = RACERS.map(({ id }) => {
      const point = tensor([...start], { dtype: "f64" }).track();
      const make: Record<RacerId, () => Optimizer | null> = {
        sgd: () => new SGD([point], { lr: rates.sgd * speed }),
        momentum: () => new SGD([point], { lr: rates.momentum * speed, momentum: 0.9 }),
        rmsprop: () => new RMSProp([point], { lr: rates.rmsprop * speed, decay: 0.9 }),
        adam: () => new Adam([point], { lr: rates.adam * speed }),
        newton: () => null,
      };
      return { point, optimizer: make[id]() };
    });
    this.racers = RACERS.map(({ id }, i) => ({
      id,
      path: [...start],
      height: at(surface, this.#runners[i]!.point).item(),
    }));
  }

  step(): void {
    this.steps++;
    this.#runners.forEach(({ point, optimizer }, i) => {
      const racer = this.racers[i]!;
      // Someone who has shot off to infinity stays there.
      if (!Number.isFinite(racer.height) || racer.height > 1e9) return;
      point.grad = null;
      at(this.#surface, point).backward();
      if (optimizer) optimizer.step();
      else newtonStep(this.#surface, point);
      racer.path.push(point.data[0]!, point.data[1]!);
      racer.height = at(this.#surface, point).item();
    });
  }
}
