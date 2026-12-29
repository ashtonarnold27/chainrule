import type { Data, Tensor } from "./tensor.ts";

/**
 * Turns gradients into steps. Optimizers write straight into the parameters: they run between
 * graphs, so there is nothing to record and no reason to copy.
 */
export abstract class Optimizer {
  readonly parameters: readonly Tensor[];
  lr: number;
  /** Steps taken so far. */
  steps = 0;

  constructor(parameters: Iterable<Tensor>, lr: number) {
    this.parameters = [...parameters];
    if (this.parameters.length === 0) throw new Error("There are no parameters to optimize.");
    this.lr = lr;
  }

  protected abstract update(value: Data, grad: Data, index: number): void;

  step(): void {
    this.steps++;
    this.parameters.forEach((p, i) => {
      if (p.grad) this.update(p.data, p.grad.data, i);
    });
  }

  zeroGrad(): void {
    for (const p of this.parameters) p.grad = null;
  }

  /** One array of zeros per parameter, for whatever an optimizer remembers between steps. */
  protected memory(): Data[] {
    return this.parameters.map((p) => p.like(0).data);
  }
}

export interface SGDOptions {
  lr: number;
  /** How much of the last step carries into this one. */
  momentum?: number;
  /** Look at the gradient where momentum is about to take us. */
  nesterov?: boolean;
  weightDecay?: number;
}

/** Stochastic gradient descent: step downhill, optionally with inertia. */
export class SGD extends Optimizer {
  readonly #velocity: Data[];
  readonly #options: Required<SGDOptions>;

  constructor(parameters: Iterable<Tensor>, options: SGDOptions) {
    super(parameters, options.lr);
    this.#options = { momentum: 0, nesterov: false, weightDecay: 0, ...options };
    this.#velocity = this.#options.momentum ? this.memory() : [];
  }

  protected update(value: Data, grad: Data, index: number): void {
    const { momentum, nesterov, weightDecay } = this.#options;
    const v = this.#velocity[index];
    for (let i = 0; i < value.length; i++) {
      let g = grad[i]! + weightDecay * value[i]!;
      if (v) {
        v[i] = momentum * v[i]! + g;
        g = nesterov ? g + momentum * v[i]! : v[i]!;
      }
      value[i]! -= this.lr * g;
    }
  }
}

/** Divides each step by the recent size of that parameter's gradients. */
export class RMSProp extends Optimizer {
  readonly #meanSquare: Data[];
  readonly #decay: number;
  readonly #eps: number;

  constructor(parameters: Iterable<Tensor>, options: { lr: number; decay?: number; eps?: number }) {
    super(parameters, options.lr);
    this.#decay = options.decay ?? 0.99;
    this.#eps = options.eps ?? 1e-8;
    this.#meanSquare = this.memory();
  }

  protected update(value: Data, grad: Data, index: number): void {
    const s = this.#meanSquare[index]!;
    for (let i = 0; i < value.length; i++) {
      const g = grad[i]!;
      s[i] = this.#decay * s[i]! + (1 - this.#decay) * g * g;
      value[i]! -= (this.lr * g) / (Math.sqrt(s[i]!) + this.#eps);
    }
  }
}

export interface AdamOptions {
  lr: number;
  beta1?: number;
  beta2?: number;
  eps?: number;
  /** Shrinks weights directly instead of through the gradient (AdamW). */
  weightDecay?: number;
}

/** Momentum and per-parameter step sizes together, with AdamW's decoupled weight decay. */
export class Adam extends Optimizer {
  readonly #mean: Data[];
  readonly #meanSquare: Data[];
  readonly #options: Required<AdamOptions>;

  constructor(parameters: Iterable<Tensor>, options: AdamOptions) {
    super(parameters, options.lr);
    this.#options = { beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 0, ...options };
    this.#mean = this.memory();
    this.#meanSquare = this.memory();
  }

  protected update(value: Data, grad: Data, index: number): void {
    const { beta1, beta2, eps, weightDecay } = this.#options;
    const m = this.#mean[index]!;
    const s = this.#meanSquare[index]!;
    // Both averages start at zero and would read low at first. Dividing by these undoes that.
    const correct1 = 1 - beta1 ** this.steps;
    const correct2 = 1 - beta2 ** this.steps;
    // Biases and gains are vectors. Shrinking them does not make a model simpler.
    const keep = 1 - (this.parameters[index]!.rank > 1 ? this.lr * weightDecay : 0);
    for (let i = 0; i < value.length; i++) {
      const g = grad[i]!;
      m[i] = beta1 * m[i]! + (1 - beta1) * g;
      s[i] = beta2 * s[i]! + (1 - beta2) * g * g;
      value[i] = value[i]! * keep - (this.lr * (m[i]! / correct1)) / (Math.sqrt(s[i]! / correct2) + eps);
    }
  }
}

/** Scales all gradients down together if their joint length exceeds `limit`. Returns that length. */
export function clipGradNorm(parameters: Iterable<Tensor>, limit: number): number {
  const grads = [...parameters].flatMap((p) => (p.grad ? [p.grad.data] : []));
  let total = 0;
  for (const g of grads) for (let i = 0; i < g.length; i++) total += g[i]! * g[i]!;
  const norm = Math.sqrt(total);
  if (norm > limit) {
    const scale = limit / norm;
    // A gradient may share its buffer with another tensor, so scale a copy.
    for (const p of parameters) if (p.grad) p.grad = p.grad.mul(scale);
  }
  return norm;
}

/**
 * A running average of the weights. Each step jumps around a little, and the average of many steps
 * is usually better than any one of them, most visibly in models that make pictures.
 */
export class WeightAverage {
  readonly #parameters: readonly Tensor[];
  readonly #average: Data[];
  readonly #keep: number;
  #updates = 0;

  constructor(parameters: Iterable<Tensor>, keep = 0.99) {
    this.#parameters = [...parameters];
    this.#average = this.#parameters.map((p) => p.data.slice());
    this.#keep = keep;
  }

  /** Takes in the current weights. Call it after each step of the optimizer. */
  update(): void {
    // A shorter memory at first, or the random starting weights would linger.
    const keep = Math.min(this.#keep, ++this.#updates / (this.#updates + 9));
    this.#parameters.forEach((p, i) => {
      const average = this.#average[i]!;
      for (let j = 0; j < average.length; j++) average[j] = average[j]! * keep + p.data[j]! * (1 - keep);
    });
  }

  /** Forgets everything but the current weights. */
  restart(): void {
    this.#updates = 0;
    this.#parameters.forEach((p, i) => this.#average[i]!.set(p.data));
  }

  /** Runs `work` with the averaged weights in place, then puts the current ones back. */
  use<T>(work: () => T): T {
    const current = this.#parameters.map((p) => p.data.slice());
    this.#parameters.forEach((p, i) => p.data.set(this.#average[i]!));
    try {
      return work();
    } finally {
      this.#parameters.forEach((p, i) => p.data.set(current[i]!));
    }
  }
}

/** A learning rate that climbs for `warmup` steps, then eases down along half a cosine. */
export function warmupCosine(step: number, peak: number, warmup: number, total: number, floor = 0): number {
  if (step < warmup) return (peak * (step + 1)) / warmup;
  const progress = Math.min((step - warmup) / Math.max(total - warmup, 1), 1);
  return floor + 0.5 * (peak - floor) * (1 + Math.cos(Math.PI * progress));
}
