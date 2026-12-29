import { conv2d, gelu, matmul, maxPool2d, relu, sigmoid, tanh, takeRows } from "../ops/index.ts";
import type { Random } from "../random.ts";
import { sizeOf } from "../shape.ts";
import { full, Tensor, zeros } from "../tensor.ts";
import { Module } from "./module.ts";

export type ActivationName = "relu" | "tanh" | "sigmoid" | "gelu" | "linear";

/**
 * Starting weights sized so that signals keep their strength through many layers: too small and
 * they fade out, too large and they explode. He's scale suits relu, which silences half its
 * inputs; Glorot's suits the rest.
 */
export function initialStd(fanIn: number, fanOut: number, activation: ActivationName): number {
  return activation === "relu" || activation === "gelu" ? Math.sqrt(2 / fanIn) : Math.sqrt(2 / (fanIn + fanOut));
}

export class Linear extends Module {
  weight: Tensor;
  bias: Tensor | null;

  constructor(
    inputs: number,
    outputs: number,
    rng: Random,
    options: { activation?: ActivationName; bias?: boolean; std?: number } = {},
  ) {
    super();
    const std = options.std ?? initialStd(inputs, outputs, options.activation ?? "linear");
    this.weight = rng.normalTensor([inputs, outputs], std).track();
    this.bias = options.bias === false ? null : zeros([outputs]).track();
  }

  forward(x: Tensor): Tensor {
    const y = matmul(x, this.weight);
    return this.bias ? y.add(this.bias) : y;
  }
}

export class Conv2d extends Module {
  weight: Tensor;
  bias: Tensor;
  readonly stride: number;
  readonly pad: number;

  constructor(
    inputs: number,
    outputs: number,
    kernel: number,
    rng: Random,
    options: { stride?: number; pad?: number; activation?: ActivationName } = {},
  ) {
    super();
    const area = kernel * kernel;
    const std = initialStd(inputs * area, outputs * area, options.activation ?? "relu");
    this.weight = rng.normalTensor([kernel, kernel, inputs, outputs], std).track();
    this.bias = zeros([outputs]).track();
    this.stride = options.stride ?? 1;
    this.pad = options.pad ?? 0;
  }

  forward(x: Tensor): Tensor {
    return conv2d(x, this.weight, this.stride, this.pad).add(this.bias);
  }
}

export class MaxPool2d extends Module {
  readonly size: number;
  constructor(size: number) {
    super();
    this.size = size;
  }
  forward(x: Tensor): Tensor {
    return maxPool2d(x, this.size);
  }
}

/** Keeps the batch axis and lines up everything else. */
export class Flatten extends Module {
  forward(x: Tensor): Tensor {
    return x.reshape(x.shape[0]!, sizeOf(x.shape.slice(1)));
  }
}

export class Activation extends Module {
  readonly kind: ActivationName;
  constructor(kind: ActivationName) {
    super();
    this.kind = kind;
  }
  forward(x: Tensor): Tensor {
    switch (this.kind) {
      case "relu": return relu(x);
      case "tanh": return tanh(x);
      case "sigmoid": return sigmoid(x);
      case "gelu": return gelu(x);
      case "linear": return x;
    }
  }
}

/** Silences a random share of its input while training, so that no unit can be relied on alone. */
export class Dropout extends Module {
  readonly rate: number;
  readonly #rng: Random;
  constructor(rate: number, rng: Random) {
    super();
    if (!(rate >= 0 && rate < 1)) throw new RangeError("The dropout rate must be at least 0 and below 1.");
    this.rate = rate;
    this.#rng = rng;
  }
  forward(x: Tensor): Tensor {
    if (!this.training || this.rate === 0) return x;
    const mask = x.like(0).detach();
    // Survivors are scaled up so that the expected signal is the same with dropout off.
    for (let i = 0; i < mask.size; i++) mask.data[i] = this.#rng.next() < this.rate ? 0 : 1 / (1 - this.rate);
    return x.mul(mask);
  }
}

/** Centres and scales each row of the last axis, then lets the network choose its own scale. */
export class LayerNorm extends Module {
  gain: Tensor;
  bias: Tensor;
  constructor(width: number) {
    super();
    this.gain = full([width], 1).track();
    this.bias = zeros([width]).track();
  }
  forward(x: Tensor): Tensor {
    const centred = x.sub(x.mean(-1, true));
    const variance = centred.square().mean(-1, true);
    return centred.mul(variance.add(1e-5).pow(-0.5)).mul(this.gain).add(this.bias);
  }
}

/** A table with one learned row per token. */
export class Embedding extends Module {
  weight: Tensor;
  constructor(count: number, width: number, rng: Random, std = 0.02) {
    super();
    this.weight = rng.normalTensor([count, width], std).track();
  }
  lookup(ids: Int32Array, leading: readonly number[]): Tensor {
    return takeRows(this.weight, ids, leading);
  }
  forward(x: Tensor): Tensor {
    return this.lookup(Int32Array.from(x.data), x.shape);
  }
}

export class Sequential extends Module {
  layers: Module[];
  constructor(...layers: Module[]) {
    super();
    this.layers = layers;
  }
  forward(x: Tensor): Tensor {
    for (const layer of this.layers) x = layer.forward(x);
    return x;
  }
  /** The output of every layer, for looking inside. */
  trace(x: Tensor): Tensor[] {
    return this.layers.map((layer) => (x = layer.forward(x)));
  }
}
