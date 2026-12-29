import { noGrad } from "../autograd.ts";
import type { Random } from "../random.ts";
import { Tensor } from "../tensor.ts";
import { LayerNorm, Linear } from "./layers.ts";
import { Module } from "./module.ts";

export interface FlowConfig {
  /** Numbers in one example: pixels in a picture, or coordinates of a point. */
  size: number;
  /** Kinds of example that can be asked for. With 0, there is nothing to ask. */
  classes: number;
  width: number;
  blocks: number;
}

export interface SampleOptions {
  /** How many straight steps to take from noise to example. */
  steps?: number;
  /** How strongly to follow the label: 0 ignores it, 1 follows it as learned, more exaggerates it. */
  guidance?: number;
}

/** The label of an example that is not told apart, or that nothing particular is asked of. */
export const ANY = -1;

/** Share of training examples whose label is hidden, so that the model also learns to do without. */
const HIDDEN = 0.1;
const WAVES = 8;
/** Near the end the way left is so short that dividing by it would blow up small errors. */
const SHORTEST = 0.05;

class FlowBlock extends Module {
  norm: LayerNorm;
  condition: Linear;
  expand: Linear;
  contract: Linear;

  constructor(width: number, conditions: number, rng: Random) {
    super();
    this.norm = new LayerNorm(width);
    this.condition = new Linear(conditions, width, rng);
    this.expand = new Linear(width, 2 * width, rng, { activation: "gelu" });
    // Starting near zero makes every block start as "change nothing".
    this.contract = new Linear(2 * width, width, rng, { std: 0.001 });
  }

  override forward(x: Tensor, condition?: Tensor): Tensor {
    const heard = this.norm.forward(x).add(this.condition.forward(condition!));
    return x.add(this.contract.forward(this.expand.forward(heard).gelu()));
  }
}

/**
 * Makes new examples out of noise, by flow matching. Picture a straight line from every piece of noise
 * (time 0) to a real example (time 1). Standing somewhere between, the model learns where the lines
 * through that spot lead on average. To make something new, start at fresh noise and keep walking
 * towards what the model sees ahead.
 */
export class FlowModel extends Module {
  input: Linear;
  blocks: FlowBlock[];
  norm: LayerNorm;
  output: Linear;
  readonly config: FlowConfig;

  constructor(config: FlowConfig, rng: Random) {
    super();
    const { size, classes, width, blocks } = config;
    this.config = config;
    this.input = new Linear(size, width, rng);
    this.blocks = Array.from({ length: blocks }, () => new FlowBlock(width, 2 * WAVES + classes + 1, rng));
    this.norm = new LayerNorm(width);
    this.output = new Linear(width, size, rng, { std: 0.001 });
  }

  /**
   * The example that each row of `x` [batch, size] seems to be on its way to. Predicting the example
   * and not the direction matters: a direction contains all the noise, and a network narrower than
   * the example cannot pass that much through.
   */
  predict(x: Tensor, times: ArrayLike<number>, labels: ArrayLike<number>): Tensor {
    const { classes } = this.config;
    const width = 2 * WAVES + classes + 1;
    const about = new Float32Array(times.length * width);
    for (let i = 0; i < times.length; i++) {
      // Waves of several lengths let the network tell nearby times apart.
      for (let k = 0; k < WAVES; k++) {
        const angle = (Math.PI / 2) * 1.8 ** k * times[i]!;
        about[i * width + 2 * k] = Math.sin(angle);
        about[i * width + 2 * k + 1] = Math.cos(angle);
      }
      const label = labels[i]!;
      if (label < ANY || label >= classes) throw new RangeError(`There is no class ${label} among ${classes}.`);
      about[i * width + 2 * WAVES + (label === ANY ? classes : label)] = 1;
    }
    const condition = new Tensor(about, [times.length, width]);
    let h = this.input.forward(x);
    for (const block of this.blocks) h = block.forward(h, condition);
    return this.output.forward(this.norm.forward(h));
  }

  override forward(x: Tensor): Tensor {
    const batch = x.shape[0]!;
    return this.predict(x, new Float32Array(batch), new Int32Array(batch).fill(ANY));
  }

  /** How wrong the model is about the direction from random spots on the way to these examples. */
  loss(examples: Tensor, labels: ArrayLike<number>, rng: Random): Tensor {
    const [batch, size] = examples.shape as [number, number];
    const x = new Float32Array(batch * size);
    const times = new Float32Array(batch);
    const weights = new Float32Array(batch);
    const told = new Int32Array(batch);
    for (let i = 0; i < batch; i++) {
      // More often in the middle, where noise and example are hardest to tell apart.
      const t = 1 / (1 + Math.exp(-rng.normal()));
      times[i] = t;
      weights[i] = 1 / Math.max(SHORTEST, 1 - t);
      told[i] = rng.next() < HIDDEN ? ANY : labels[i]!;
      for (let j = i * size; j < (i + 1) * size; j++) x[j] = (1 - t) * rng.normal() + t * examples.data[j]!;
    }
    // Being wrong about the end by e means being wrong about the direction by e / (1 - t).
    return this.predict(new Tensor(x, [batch, size]), times, told)
      .sub(examples).mul(new Tensor(weights, [batch, 1])).square().mean();
  }

  /** Where the flow carries each row of `x` at time `t` below 1, per unit of time. */
  velocity(x: Tensor, t: number, labels: ArrayLike<number>, guidance = 1): Tensor {
    return noGrad(() => this.#ahead(x, t, labels, guidance).sub(x).mul(1 / (1 - t)));
  }

  /** Turns noise [batch, size] into examples. Yields every stage, from the noise itself to the result. */
  *sample(noise: Tensor, labels: ArrayLike<number>, options: SampleOptions = {}): Generator<Tensor> {
    const { steps = 16, guidance = 1 } = options;
    let x = noise.detach();
    yield x;
    for (let i = 0; i < steps; i++) {
      // A step covers its share of the way that is left, so the last one arrives.
      x = noGrad(() => x.add(this.#ahead(x, i / steps, labels, guidance).sub(x).mul(1 / (steps - i))));
      yield x;
    }
  }

  #ahead(x: Tensor, t: number, labels: ArrayLike<number>, guidance: number): Tensor {
    const times = new Float32Array(labels.length).fill(t);
    if (guidance === 1) return this.predict(x, times, labels);
    const free = this.predict(x, times, new Int32Array(labels.length).fill(ANY));
    if (guidance === 0) return free;
    // What the label changes, exaggerated ("classifier-free guidance").
    return free.add(this.predict(x, times, labels).sub(free).mul(guidance));
  }
}
