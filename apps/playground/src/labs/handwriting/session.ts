import { Adam, Crew, FlowModel, Random, Tensor, warmupCosine, WeightAverage, type Task } from "chainrule";
import { History, type HistoryView } from "../../engine/history.ts";
import { nobody, SHARDS, type Session } from "../../engine/protocol.ts";
import { pack, unpack } from "../../engine/trained.ts";
import type { DigitData } from "../digits/session.ts";

export interface HandwritingConfig {
  data: DigitData;
  seed: number;
}

export interface Wish {
  /** The digits to write. */
  digits: number[];
  /** Another seed gives other noise, and so another handwriting. */
  noise: number;
  steps: number;
  guidance: number;
}

export interface HandwritingFrame {
  digits: number[];
  /** All stages of every digit asked for, [stage, digit, pixel], from noise to finished. */
  stages: Float32Array;
  /** For each digit asked for, the most similar picture among those it learned from. */
  closest: Float32Array;
  /** Four rows of 0 to 9, always from the same noise. */
  sheet: Float32Array;
  /** How many digits on the sheet are most like a real digit of the right kind. */
  recognised: number;
  history: HistoryView;
  parameters: number;
}

/** Pictures are halved to 14 x 14: a quarter of the numbers, and still easy to read. */
export const SIDE = 14;
export const AREA = SIDE * SIDE;
export const SHEET = 40;
export const LIMIT = 3000;
const BATCH = 128;
/** Writing the sheet costs as much as a few steps of training, so it waits for some to have passed. */
const REFRESH = 25;
const PEAK_RATE = 3e-3;

export interface HandwritingShard {
  examples: Float32Array;
  labels: number[];
  /** For the noise, so that it does not matter who works on this shard. */
  seed: number;
}

const build = (rng: Random): FlowModel => new FlowModel({ size: AREA, classes: 10, width: 160, blocks: 3 }, rng);

function taskOf(model: FlowModel): Task<HandwritingShard> {
  return {
    parameters: model.parameters(),
    loss: ({ examples, labels, seed }) => model.loss(new Tensor(examples, [labels.length, AREA]), labels, new Random(seed)),
  };
}

/** The same work for a helper, which gets its weights with every batch. */
export const handwritingTask = (): Task<HandwritingShard> => taskOf(build(new Random()));

export class HandwritingSession implements Session<HandwritingFrame, Wish> {
  readonly limit = LIMIT;
  readonly #labels: Uint8Array;
  readonly #train: number;
  /** The training pictures, from -1 (paper) to 1 (ink). */
  readonly #pictures: Float32Array;
  readonly #rng: Random;
  readonly #model: FlowModel;
  readonly #crew: Crew<HandwritingShard>;
  readonly #optimizer: Adam;
  readonly #average: WeightAverage;
  readonly #history = new History(["loss"], 300);
  readonly #sheetNoise: Tensor;
  #wish: Wish = { digits: [], noise: 1, steps: 16, guidance: 2 };
  #steps = 0;
  #smooth = NaN;
  #written = -1;
  #sheet: Float32Array = new Float32Array(SHEET * AREA);
  #recognised = 0;
  #answer = { digits: [] as number[], stages: new Float32Array(0), closest: new Float32Array(0) };

  constructor({ data, seed }: HandwritingConfig, hire = nobody) {
    this.#labels = data.labels;
    this.#train = data.train;
    this.#pictures = halve(data.pixels, data.train);
    this.#rng = new Random(seed);
    this.#model = build(this.#rng);
    const task = taskOf(this.#model);
    const { parameters } = task;
    this.#crew = new Crew(task, hire("handwriting", null));
    this.#optimizer = new Adam(parameters, { lr: PEAK_RATE });
    this.#average = new WeightAverage(parameters, 0.995);
    this.#sheetNoise = noise(SHEET, 5);
  }

  async step(): Promise<void> {
    const shards = Array.from({ length: SHARDS }, () => this.#pick(BATCH / SHARDS));
    this.#optimizer.lr = warmupCosine(this.#steps, PEAK_RATE, 50, LIMIT, PEAK_RATE / 10);
    const loss = await this.#crew.gradients(shards);
    this.#optimizer.step();
    this.#average.update();
    this.#smooth = this.#steps === 0 ? loss : 0.95 * this.#smooth + 0.05 * loss;
    this.#history.add(this.#steps, { loss: this.#smooth });
    this.#steps++;
  }

  save(exact = false): Uint8Array {
    return this.#average.use(() => pack(this.#model, this.#steps, this.#history, exact));
  }

  load(file: Uint8Array): number {
    this.#steps = unpack(file, this.#model, this.#history);
    this.#average.restart();
    this.#written = -1;
    return this.#steps;
  }

  tell(wish: Wish): void {
    this.#wish = wish;
    this.#average.use(() => this.#write());
  }

  frame(): HandwritingFrame {
    if (this.#written < 0 || this.#steps - this.#written >= REFRESH || this.#steps === LIMIT) {
      this.#written = this.#steps;
      this.#average.use(() => {
        this.#write();
        this.#fillSheet();
      });
    }
    return {
      ...this.#answer,
      sheet: this.#sheet,
      recognised: this.#recognised,
      history: this.#history.view(),
      parameters: this.#model.parameterCount(),
    };
  }

  #pick(count: number): HandwritingShard {
    const examples = new Float32Array(count * AREA);
    const labels = Array.from({ length: count }, (_, i) => {
      const pick = this.#rng.int(this.#train);
      examples.set(this.#pictures.subarray(pick * AREA, (pick + 1) * AREA), i * AREA);
      return this.#labels[pick]!;
    });
    return { examples, labels, seed: this.#rng.int(2 ** 31) };
  }

  /** Writes what was asked for. */
  #write(): void {
    const { digits, noise: seed, steps, guidance } = this.#wish;
    const stages = new Float32Array((steps + 1) * digits.length * AREA);
    const closest = new Float32Array(digits.length * AREA);
    if (digits.length > 0) {
      let at = 0;
      for (const stage of this.#model.sample(noise(digits.length, seed), digits, { steps, guidance })) {
        stages.set(stage.data, at);
        at += stage.size;
      }
      const written = stages.subarray(steps * digits.length * AREA);
      digits.forEach((_, i) => {
        const match = this.#closest(written, i);
        closest.set(this.#pictures.subarray(match * AREA, (match + 1) * AREA), i * AREA);
      });
    }
    this.#answer = { digits, stages, closest };
  }

  #fillSheet(): void {
    const labels = Array.from({ length: SHEET }, (_, i) => i % 10);
    for (const stage of this.#model.sample(this.#sheetNoise, labels, { steps: 12, guidance: 2 })) {
      this.#sheet = stage.data as Float32Array;
    }
    this.#recognised = labels.filter((wanted, i) => this.#labels[this.#closest(this.#sheet, i)] === wanted).length;
  }

  /** Which training picture differs least from picture `index`, comparing pixel by pixel. */
  #closest(pictures: Float32Array, index: number): number {
    let [best, least] = [0, Infinity];
    for (let p = 0; p < this.#train; p++) {
      let distance = 0;
      // Most candidates are out of the race long before their last row.
      for (let row = 0; row < AREA && distance < least; row += SIDE) {
        for (let j = row; j < row + SIDE; j++) {
          distance += (pictures[index * AREA + j]! - this.#pictures[p * AREA + j]!) ** 2;
        }
      }
      if (distance < least) [best, least] = [p, distance];
    }
    return best;
  }
}

function noise(count: number, seed: number): Tensor {
  return new Random(seed).normalTensor([count, AREA], 1);
}

/** Averages every 2 x 2 pixels of the first `count` pictures, and stretches 0..255 to -1..1. */
export function halve(pixels: Uint8Array, count: number): Float32Array {
  const out = new Float32Array(count * AREA);
  for (let i = 0; i < out.length; i++) {
    const [picture, pixel] = [Math.floor(i / AREA), i % AREA];
    const at = picture * 784 + Math.floor(pixel / SIDE) * 56 + (pixel % SIDE) * 2;
    out[i] = (pixels[at]! + pixels[at + 1]! + pixels[at + 28]! + pixels[at + 29]!) / 510 - 1;
  }
  return out;
}
