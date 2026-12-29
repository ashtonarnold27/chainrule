import { sizeOf, type Shape } from "./shape.ts";
import { Tensor, type DType } from "./tensor.ts";

/**
 * A seeded generator (sfc32). `Math.random` cannot be seeded, and a run that cannot be repeated
 * cannot be debugged.
 */
export class Random {
  #a: number;
  #b: number;
  #c: number;
  #counter = 1;
  #spare: number | null = null;

  constructor(seed = 0) {
    this.#a = seed | 0;
    this.#b = 0x9e3779b9 | 0;
    this.#c = 0x243f6a88 | 0;
    for (let i = 0; i < 12; i++) this.#bits();
  }

  #bits(): number {
    const t = (((this.#a + this.#b) | 0) + this.#counter) | 0;
    this.#counter = (this.#counter + 1) | 0;
    this.#a = this.#b ^ (this.#b >>> 9);
    this.#b = (this.#c + (this.#c << 3)) | 0;
    this.#c = (((this.#c << 21) | (this.#c >>> 11)) + t) | 0;
    return t >>> 0;
  }

  /** Uniform in [0, 1). */
  next(): number {
    return this.#bits() / 4294967296;
  }
  uniform(low: number, high: number): number {
    return low + (high - low) * this.next();
  }
  /** A whole number from 0 up to, but not including, `n`. */
  int(n: number): number {
    return Math.floor(this.next() * n);
  }
  /** Standard normal, two at a time by the Box-Muller transform. */
  normal(): number {
    if (this.#spare !== null) {
      const z = this.#spare;
      this.#spare = null;
      return z;
    }
    const r = Math.sqrt(-2 * Math.log(1 - this.next()));
    const angle = 2 * Math.PI * this.next();
    this.#spare = r * Math.sin(angle);
    return r * Math.cos(angle);
  }

  shuffle<T extends { length: number; [i: number]: unknown }>(items: T): T {
    for (let i = items.length - 1; i > 0; i--) {
      const j = this.int(i + 1);
      const kept = items[i];
      items[i] = items[j];
      items[j] = kept;
    }
    return items;
  }

  /** Draws an index with probability proportional to its weight. */
  choice(weights: ArrayLike<number>): number {
    let total = 0;
    for (let i = 0; i < weights.length; i++) total += weights[i]!;
    let left = this.next() * total;
    for (let i = 0; i < weights.length; i++) {
      left -= weights[i]!;
      if (left < 0) return i;
    }
    return weights.length - 1;
  }

  normalTensor(shape: Shape, std = 1, dtype: DType = "f32"): Tensor {
    return this.#fill(shape, dtype, () => std * this.normal());
  }
  uniformTensor(shape: Shape, low: number, high: number, dtype: DType = "f32"): Tensor {
    return this.#fill(shape, dtype, () => this.uniform(low, high));
  }
  #fill(shape: Shape, dtype: DType, draw: () => number): Tensor {
    const n = sizeOf(shape);
    const data = dtype === "f64" ? new Float64Array(n) : new Float32Array(n);
    for (let i = 0; i < n; i++) data[i] = draw();
    return new Tensor(data, shape);
  }
}
