import {
  Activation, Adam, binaryCrossEntropy, Linear, noGrad, Random, SGD, Sequential, Tensor,
  type ActivationName, type Module, type Optimizer,
} from "chainrule";
import { History, type HistoryView } from "../../engine/history.ts";
import type { Session } from "../../engine/protocol.ts";
import type { Points } from "./datasets.ts";

export interface ShapesConfig {
  /** Neurons in each hidden layer. */
  hidden: number[];
  activation: ActivationName;
  optimizer: "adam" | "momentum" | "sgd";
  lr: number;
  seed: number;
  train: Points;
  /** Points the network never learns from, to check that it understood rather than memorised. */
  test: Points | null;
}

/** New points join in without starting the network over. */
export type ShapesCommand = { lr: number } | { train: Points };

export interface ShapesFrame {
  /** The network's answer over the square, from -1 (surely class 0) to 1 (surely class 1). */
  field: Float32Array;
  /** For each hidden layer, each neuron's output over the square, scaled to between -1 and 1. */
  neurons: Float32Array[][];
  /** For each layer, weights [from, to] in row-major order. */
  weights: { from: number; to: number; values: Float32Array }[];
  loss: number;
  testLoss: number;
  accuracy: number;
  testAccuracy: number;
  history: HistoryView;
}

/** Samples per side of the big picture and of each neuron's picture. */
export const FIELD = 72;
export const TILE = 24;
const BATCH = 40;

export class ShapesSession implements Session<ShapesFrame, ShapesCommand> {
  readonly pace = 240;
  readonly #config: Omit<ShapesConfig, "train">;
  #train: Points;
  readonly #rng: Random;
  readonly #model: Sequential;
  readonly #optimizer: Optimizer;
  readonly #history = new History(["train", "test"]);
  #order = new Int32Array(0);
  #cursor = 0;
  #steps = 0;

  constructor(config: ShapesConfig) {
    this.#config = config;
    this.#train = config.train;
    this.#rng = new Random(config.seed);
    const layers: Module[] = [];
    let width = 2;
    for (const next of config.hidden) {
      layers.push(new Linear(width, next, this.#rng, { activation: config.activation }));
      layers.push(new Activation(config.activation));
      width = next;
    }
    layers.push(new Linear(width, 1, this.#rng));
    this.#model = new Sequential(...layers);
    const parameters = this.#model.parameters();
    this.#optimizer =
      config.optimizer === "adam"
        ? new Adam(parameters, { lr: config.lr })
        : new SGD(parameters, { lr: config.lr, momentum: config.optimizer === "momentum" ? 0.9 : 0 });
    this.#deal();
    this.#measure();
  }

  step(): void {
    const { xy, label } = this.#train;
    const size = Math.min(BATCH, label.length);
    if (size === 0) return;
    const x = new Float32Array(size * 2);
    const y = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      if (this.#cursor === this.#order.length) {
        this.#deal();
      }
      const at = this.#order[this.#cursor++]!;
      x[2 * i] = xy[2 * at]!;
      x[2 * i + 1] = xy[2 * at + 1]!;
      y[i] = label[at]!;
    }
    this.#optimizer.zeroGrad();
    const logits = this.#model.forward(new Tensor(x, [size, 2])).reshape(size);
    binaryCrossEntropy(logits, new Tensor(y, [size])).backward();
    this.#optimizer.step();
    this.#steps++;
    if (this.#history.wants(this.#steps)) this.#measure();
  }

  tell(command: ShapesCommand): void {
    if ("lr" in command) this.#optimizer.lr = command.lr;
    else {
      this.#train = command.train;
      this.#deal();
    }
  }

  frame(): ShapesFrame {
    return noGrad(() => {
      const answer = this.#model.forward(grid(FIELD)).data;
      const outputs = this.#model.trace(grid(TILE));
      const linears = this.#model.layers.filter((l) => l instanceof Linear);
      const train = this.#score(this.#train);
      const test = this.#config.test ? this.#score(this.#config.test) : { loss: NaN, accuracy: NaN };
      return {
        // tanh(z / 2) is the probability stretched from 0..1 to -1..1.
        field: answer.map((z) => Math.tanh(z / 2)) as Float32Array,
        neurons: this.#config.hidden.map((width, i) => columns(outputs[2 * i + 1]!, width)),
        weights: linears.map(({ weight }) => ({
          from: weight.shape[0]!,
          to: weight.shape[1]!,
          values: weight.data.slice() as Float32Array,
        })),
        loss: train.loss,
        accuracy: train.accuracy,
        testLoss: test.loss,
        testAccuracy: test.accuracy,
        history: this.#history.view(),
      };
    });
  }

  /** Puts the points in a new random order, so that every pass sees each of them once. */
  #deal(): void {
    this.#order = this.#rng.shuffle(Int32Array.from({ length: this.#train.label.length }, (_, i) => i));
    this.#cursor = 0;
  }

  #measure(): void {
    const { test } = this.#config;
    noGrad(() =>
      this.#history.add(this.#steps, {
        train: this.#score(this.#train).loss,
        test: test ? this.#score(test).loss : NaN,
      }),
    );
  }

  #score({ xy, label }: Points): { loss: number; accuracy: number } {
    if (label.length === 0) return { loss: NaN, accuracy: NaN };
    const logits = this.#model.forward(new Tensor(xy, [label.length, 2])).reshape(label.length);
    const right = label.reduce((n, wanted, i) => n + Number(logits.data[i]! > 0 === wanted > 0), 0);
    return {
      loss: binaryCrossEntropy(logits, new Tensor(label, [label.length])).item(),
      accuracy: right / label.length,
    };
  }
}

/** The centre of every cell of an n x n picture of the square, top row first. */
function grid(n: number): Tensor {
  const xy = new Float32Array(n * n * 2);
  for (let row = 0, i = 0; row < n; row++) {
    for (let column = 0; column < n; column++) {
      xy[i++] = ((column + 0.5) / n) * 2 - 1;
      xy[i++] = 1 - ((row + 0.5) / n) * 2;
    }
  }
  return new Tensor(xy, [n * n, 2]);
}

/** Splits [points, neurons] into one picture per neuron, each scaled by its strongest value. */
function columns(t: Tensor, width: number): Float32Array[] {
  return Array.from({ length: width }, (_, j) => {
    const picture = new Float32Array(t.size / width);
    let top = 1e-6;
    for (let i = 0; i < picture.length; i++) {
      picture[i] = t.data[i * width + j]!;
      top = Math.max(top, Math.abs(picture[i]!));
    }
    for (let i = 0; i < picture.length; i++) picture[i]! /= top;
    return picture;
  });
}
