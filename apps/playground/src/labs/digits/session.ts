import {
  Activation, Adam, argmax, Conv2d, Crew, crossEntropy, Flatten, grad, Linear, MaxPool2d, noGrad, Random,
  Sequential, Tensor, type Task,
} from "chainrule";
import { History, type HistoryView } from "../../engine/history.ts";
import { nobody, SHARDS, type Session } from "../../engine/protocol.ts";
import { pack, unpack } from "../../engine/trained.ts";

export interface DigitData {
  /** 28 x 28 bytes per image, training images first. */
  pixels: Uint8Array;
  labels: Uint8Array;
  train: number;
  test: number;
}

export interface DigitsConfig {
  data: DigitData;
  seed: number;
  lr: number;
}

export type DigitsCommand = { look: Float32Array };

/** A stack of small pictures, one per channel, in [height, width, channels] order. */
export interface Maps {
  size: number;
  channels: number;
  values: Float32Array;
}

export interface DigitsFrame {
  /** How likely each digit is, for the picture on the pad. */
  guess: Float32Array;
  /** How much each pixel pushes the winning digit up or down, from -1 to 1. */
  evidence: Float32Array;
  filters: Maps;
  first: Maps;
  second: Maps;
  /** Accuracy on the held-out digits, and the ones it gets most wrong. */
  accuracy: number;
  mistakes: { index: number; label: number; guess: number }[];
  mistakeCount: number;
  history: HistoryView;
  parameters: number;
}

export const SIDE = 28;
const AREA = SIDE * SIDE;
const BATCH = 64;
/** Held-out digits checked after each step. All 1,000 every time would halve the speed. */
const PART = 50;

export interface DigitsShard {
  images: Float32Array;
  labels: number[];
}

const build = (rng: Random): Sequential =>
  new Sequential(
    new Conv2d(1, 8, 3, rng, { pad: 1 }), new Activation("relu"), new MaxPool2d(2),
    new Conv2d(8, 16, 3, rng, { pad: 1 }), new Activation("relu"), new MaxPool2d(2),
    new Flatten(), new Linear(7 * 7 * 16, 10, rng),
  );

function taskOf(model: Sequential): Task<DigitsShard> {
  return {
    parameters: model.parameters(),
    loss: ({ images, labels }) =>
      crossEntropy(model.forward(new Tensor(images, [labels.length, SIDE, SIDE, 1])), labels),
  };
}

/** The same work for a helper, which gets its weights with every batch. */
export const digitsTask = (): Task<DigitsShard> => taskOf(build(new Random()));

export class DigitsSession implements Session<DigitsFrame, DigitsCommand> {
  readonly limit = 2500;
  readonly #data: DigitData;
  readonly #rng: Random;
  readonly #model: Sequential;
  readonly #crew: Crew<DigitsShard>;
  readonly #optimizer: Adam;
  readonly #history = new History(["loss"], 300);
  readonly #parameters: number;
  /** The network's latest answer to each held-out digit, and how unsure it was of the truth. */
  readonly #answers: Uint8Array;
  readonly #surprise: Float32Array;
  #looking: Float32Array = new Float32Array(AREA);
  #cursor = 0;
  #steps = 0;
  #smooth = NaN;

  constructor({ data, seed, lr }: DigitsConfig, hire = nobody) {
    this.#data = data;
    this.#rng = new Random(seed);
    this.#model = build(this.#rng);
    this.#crew = new Crew(taskOf(this.#model), hire("digits", null));
    this.#parameters = this.#model.parameterCount();
    this.#optimizer = new Adam(this.#model.parameters(), { lr });
    this.#answers = new Uint8Array(data.test);
    this.#surprise = new Float32Array(data.test);
    while (this.#cursor < data.test) this.#checkSome(200);
  }

  async step(): Promise<void> {
    const { labels, train } = this.#data;
    const loss = await this.#crew.gradients(Array.from({ length: SHARDS }, () => {
      const picks = Array.from({ length: BATCH / SHARDS }, () => this.#rng.int(train));
      return { images: this.#images(picks).data as Float32Array, labels: picks.map((i) => labels[i]!) };
    }));
    this.#optimizer.step();
    // One batch's loss jumps around. A running average shows the trend.
    this.#smooth = this.#steps === 0 ? loss : 0.9 * this.#smooth + 0.1 * loss;
    this.#history.add(this.#steps, { loss: this.#smooth });
    this.#steps++;
    this.#checkSome(PART);
  }

  save(exact = false): Uint8Array {
    return pack(this.#model, this.#steps, this.#history, exact);
  }

  load(file: Uint8Array): number {
    this.#steps = unpack(file, this.#model, this.#history);
    this.#cursor = 0;
    while (this.#cursor < this.#data.test) this.#checkSome(200);
    return this.#steps;
  }

  tell({ look }: DigitsCommand): void {
    this.#looking = look;
  }

  frame(): DigitsFrame {
    const input = new Tensor(this.#looking, [1, SIDE, SIDE, 1]).track();
    const layers = this.#model.trace(input);
    const logits = layers.at(-1)!;
    const best = argmax(logits)[0]!;
    const [slope] = grad(logits.slice(1, best, best + 1).sum(), [input]);
    // Slope times brightness: what the ink that is there contributes.
    const evidence = normalise(noGrad(() => slope!.mul(input)).data as Float32Array);
    const { weight } = this.#model.layers[0] as Conv2d;
    const wrong: DigitsFrame["mistakes"] = [];
    for (let i = 0; i < this.#data.test; i++) {
      const label = this.#data.labels[this.#data.train + i]!;
      if (this.#answers[i] !== label) wrong.push({ index: i, label, guess: this.#answers[i]! });
    }
    wrong.sort((a, b) => this.#surprise[b.index]! - this.#surprise[a.index]!);
    return {
      guess: noGrad(() => logits.softmax()).data as Float32Array,
      evidence,
      filters: { size: 3, channels: 8, values: weight.data.slice() as Float32Array },
      first: { size: 28, channels: 8, values: layers[1]!.data as Float32Array },
      second: { size: 14, channels: 16, values: layers[4]!.data as Float32Array },
      accuracy: 1 - wrong.length / this.#data.test,
      mistakes: wrong.slice(0, 12),
      mistakeCount: wrong.length,
      history: this.#history.view(),
      parameters: this.#parameters,
    };
  }

  #images(indices: readonly number[]): Tensor {
    const out = new Float32Array(indices.length * AREA);
    indices.forEach((index, i) => {
      for (let p = 0; p < AREA; p++) out[i * AREA + p] = this.#data.pixels[index * AREA + p]! / 255;
    });
    return new Tensor(out, [indices.length, SIDE, SIDE, 1]);
  }

  /** Re-examines the next few held-out digits, going round and round. */
  #checkSome(count: number): void {
    const { train, test, labels } = this.#data;
    const start = this.#cursor % test;
    const indices = Array.from({ length: Math.min(count, test - start) }, (_, i) => start + i);
    const logs = noGrad(() => this.#model.forward(this.#images(indices.map((i) => train + i))).logSoftmax());
    const answers = argmax(logs);
    indices.forEach((i, row) => {
      this.#answers[i] = answers[row]!;
      this.#surprise[i] = -logs.data[row * 10 + labels[train + i]!]!;
    });
    this.#cursor += indices.length;
  }
}

function normalise(values: Float32Array): Float32Array {
  const top = values.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9);
  return values.map((v) => v / top);
}
