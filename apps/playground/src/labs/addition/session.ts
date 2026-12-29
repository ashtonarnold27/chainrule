import {
  Adam, Crew, crossEntropy, Embedding, Linear, Module, noGrad, Random, Tensor, warmupCosine, type Task,
} from "chainrule";
import { History, type HistoryView } from "../../engine/history.ts";
import { nobody, SHARDS, type Session } from "../../engine/protocol.ts";
import { pack, unpack } from "../../engine/trained.ts";

export interface AdditionConfig {
  /** How strongly weights are pulled towards zero. */
  decay: number;
  seed: number;
}

/** Which parts of its picture of the numbers the network may use while it answers. */
export type Parts = "all" | "clocks" | "rest";

export interface AdditionCommand {
  a: number;
  b: number;
  parts: Parts;
}

export interface Clock {
  /** How often one goes around it while counting from 0 to HOURS. */
  turns: number;
  /** Its share in telling the numbers apart. */
  share: number;
  /** Where the network puts each number, as x, y. On average 1 from the centre. */
  xy: Float32Array;
}

export interface AdditionFrame {
  a: number;
  b: number;
  /** How sure the network is of the right answer, for a down and b across. */
  sure: Float32Array;
  /** The likeliest answers to a + b. */
  answers: { sum: number; probability: number }[];
  practised: boolean;
  /** Share of right answers on sums it trains on, and on the others. */
  right: { seen: number; unseen: number };
  clocks: Clock[];
  history: HistoryView;
}

export const HOURS = 59;
export const CLOCKS = 6;
export const LIMIT = 2000;
const WIDTH = 64;
const HIDDEN = 128;
const REFRESH = 10;

/** Both numbers become vectors, and the vectors are added. Only one layer is left to make sense of that. */
export class Adder extends Module {
  numbers: Embedding;
  hidden: Linear;
  output: Linear;

  constructor(rng: Random) {
    super();
    this.numbers = new Embedding(HOURS, WIDTH, rng);
    this.hidden = new Linear(WIDTH, HIDDEN, rng);
    this.output = new Linear(HIDDEN, HOURS, rng);
  }

  logits(a: Int32Array, b: Int32Array): Tensor {
    const both = this.numbers.lookup(a, [a.length]).add(this.numbers.lookup(b, [b.length]));
    return this.output.forward(this.hidden.forward(both).square());
  }

  override forward(pairs: Tensor): Tensor {
    const side = (i: number): Int32Array => Int32Array.from({ length: pairs.shape[0]! }, (_, r) => pairs.data[2 * r + i]!);
    return this.logits(side(0), side(1));
  }
}

interface AdditionShard {
  a: Int32Array;
  b: Int32Array;
}

const sums = (a: Int32Array, b: Int32Array): Int32Array => a.map((v, i) => (v + b[i]!) % HOURS);

const taskOf = (model: Adder): Task<AdditionShard> => ({
  parameters: model.parameters(),
  loss: ({ a, b }) => crossEntropy(model.logits(a, b), sums(a, b)),
});

/** The same work for a helper, which gets its weights with every batch. */
export const additionTask = (): Task<AdditionShard> => taskOf(new Adder(new Random()));

/**
 * Half of all sums, as a mask over the table. If a + b is in it then so is b + a: they are the same to
 * this network, and could not count as unseen.
 */
export function practice(rng: Random): Uint8Array {
  const pairs: [number, number][] = [];
  for (let a = 0; a < HOURS; a++) for (let b = a; b < HOURS; b++) pairs.push([a, b]);
  for (let i = pairs.length - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    [pairs[i], pairs[j]] = [pairs[j]!, pairs[i]!];
  }
  const seen = new Uint8Array(HOURS * HOURS);
  for (const [a, b] of pairs.slice(0, pairs.length / 2)) seen[a * HOURS + b] = seen[b * HOURS + a] = 1;
  return seen;
}

/**
 * The vectors of all numbers, taken apart into waves of 1 to HOURS / 2 turns: what the vectors have in
 * common with a cosine and a sine of the number. Any vectors can be written as such waves plus an average.
 */
export function waves(vectors: Float32Array): { turns: number; share: number; cos: Float32Array; sin: Float32Array }[] {
  const width = vectors.length / HOURS;
  const out = Array.from({ length: (HOURS - 1) / 2 }, (_, i) => {
    const turns = i + 1;
    const [cos, sin] = [new Float32Array(width), new Float32Array(width)];
    let power = 0;
    for (let j = 0; j < width; j++) {
      let [c, s] = [0, 0];
      for (let n = 0; n < HOURS; n++) {
        const angle = (2 * Math.PI * turns * n) / HOURS;
        c += vectors[n * width + j]! * Math.cos(angle);
        s += vectors[n * width + j]! * Math.sin(angle);
      }
      cos[j] = (2 * c) / HOURS;
      sin[j] = (2 * s) / HOURS;
      power += c * c + s * s;
    }
    return { turns, share: power, cos, sin };
  });
  const total = out.reduce((sum, w) => sum + w.share, 0);
  for (const wave of out) wave.share /= total;
  return out.toSorted((x, y) => y.share - x.share);
}

/** The numbers seen along the two directions of one wave. If they lie on a circle, it is a clock. */
function clock(vectors: Float32Array, { turns, share, cos, sin }: ReturnType<typeof waves>[number]): Clock {
  const width = cos.length;
  const xy = new Float32Array(2 * HOURS);
  [cos, sin].forEach((axis, side) => {
    const length = Math.hypot(...axis) || 1;
    for (let n = 0; n < HOURS; n++) {
      for (let j = 0; j < width; j++) xy[2 * n + side]! += (vectors[n * width + j]! * axis[j]!) / length;
    }
    const middle = xy.reduce((sum, v, i) => (i % 2 === side ? sum + v : sum), 0) / HOURS;
    for (let n = 0; n < HOURS; n++) xy[2 * n + side]! -= middle;
  });
  const radius = Math.sqrt(xy.reduce((sum, v) => sum + v * v, 0) / HOURS) || 1;
  return { turns, share, xy: xy.map((v) => v / radius) };
}

export class AdditionSession implements Session<AdditionFrame, AdditionCommand> {
  readonly limit = LIMIT;
  readonly #model: Adder;
  readonly #crew: Crew<AdditionShard>;
  readonly #optimizer: Adam;
  readonly #history = new History(["seen", "unseen"], 400);
  readonly #seen: Uint8Array;
  readonly #shards: AdditionShard[];
  #command: AdditionCommand = { a: 45, b: 30, parts: "all" };
  #steps = 0;
  #examined = -1;
  #frame: Omit<AdditionFrame, "history"> | null = null;

  constructor({ decay, seed }: AdditionConfig, hire = nobody) {
    const rng = new Random(seed);
    this.#model = new Adder(rng);
    const task = taskOf(this.#model);
    this.#crew = new Crew(task, hire("addition", null));
    this.#optimizer = new Adam(task.parameters, { lr: 0, beta2: 0.98, weightDecay: decay });
    this.#seen = practice(rng);
    const cells = Array.from(this.#seen.keys()).filter((i) => this.#seen[i]);
    // Every shard counts equally, so all have to be of one size. Up to three sums are practised twice.
    while (cells.length % SHARDS !== 0) cells.push(cells[cells.length % SHARDS]!);
    this.#shards = Array.from({ length: SHARDS }, (_, s) => {
      const mine = cells.filter((_, i) => i % SHARDS === s);
      return { a: Int32Array.from(mine, (i) => Math.floor(i / HOURS)), b: Int32Array.from(mine, (i) => i % HOURS) };
    });
  }

  async step(): Promise<void> {
    if (this.#steps % REFRESH === 0) this.#note();
    this.#optimizer.lr = warmupCosine(this.#steps, 5e-3, 10, LIMIT, 1e-3);
    // The whole half of the table every time, with nothing random about it.
    await this.#crew.gradients(this.#shards);
    this.#optimizer.step();
    this.#steps++;
    if (this.#steps === LIMIT) this.#note();
  }

  save(exact = false): Uint8Array {
    return pack(this.#model, this.#steps, this.#history, exact);
  }

  load(file: Uint8Array): number {
    this.#steps = unpack(file, this.#model, this.#history);
    this.#examined = -1;
    return this.#steps;
  }

  tell(command: AdditionCommand): void {
    this.#command = command;
    this.#examined = -1;
  }

  frame(): AdditionFrame {
    if (!this.#frame || this.#examined < 0 || this.#steps - this.#examined >= REFRESH || this.#steps === LIMIT) {
      this.#examined = this.#steps;
      this.#frame = this.#look();
    }
    return { ...this.#frame, history: this.#history.view() };
  }

  #note(): void {
    const { seen, unseen } = this.#judge(this.#odds()).right;
    this.#history.add(this.#steps, { seen: 100 * seen, unseen: 100 * unseen });
  }

  /** The answers to every sum in the table: [a, b, answer]. */
  #odds(): Float32Array {
    const all = Int32Array.from({ length: HOURS * HOURS }, (_, i) => i);
    const [a, b] = [all.map((i) => Math.floor(i / HOURS)), all.map((i) => i % HOURS)];
    return noGrad(() => this.#model.logits(a, b).softmax()).data as Float32Array;
  }

  #judge(odds: Float32Array): Pick<AdditionFrame, "sure" | "right"> {
    const sure = new Float32Array(HOURS * HOURS);
    const [right, count] = [[0, 0], [0, 0]];
    for (let i = 0; i < sure.length; i++) {
      const answer = odds.subarray(i * HOURS, (i + 1) * HOURS);
      sure[i] = answer[(Math.floor(i / HOURS) + (i % HOURS)) % HOURS]!;
      const group = this.#seen[i]!;
      right[group]! += Number(sure[i] === Math.max(...answer));
      count[group]!++;
    }
    return { sure, right: { seen: right[1]! / count[1]!, unseen: right[0]! / count[0]! } };
  }

  #look(): Omit<AdditionFrame, "history"> {
    const { a, b, parts } = this.#command;
    const vectors = this.#model.numbers.weight.data as Float32Array;
    const strongest = waves(vectors).slice(0, CLOCKS);
    const clocks = strongest.map((w) => clock(vectors, w));
    const odds = parts === "all" ? this.#odds() : this.#with(parts, strongest);
    const at = (a * HOURS + b) * HOURS;
    return {
      a, b, clocks, ...this.#judge(odds),
      practised: this.#seen[a * HOURS + b] === 1,
      answers: Array.from(odds.subarray(at, at + HOURS), (probability, sum) => ({ sum, probability }))
        .toSorted((x, y) => y.probability - x.probability).slice(0, 3),
    };
  }

  /** The answers when the numbers keep only what lies on the clocks, or everything but that. */
  #with(parts: "clocks" | "rest", clocks: ReturnType<typeof waves>): Float32Array {
    const vectors = this.#model.numbers.weight.data as Float32Array;
    const whole = vectors.slice();
    const onClocks = new Float32Array(whole.length);
    for (const { turns, cos, sin } of clocks) {
      for (let i = 0; i < whole.length; i++) {
        const angle = (2 * Math.PI * turns * Math.floor(i / WIDTH)) / HOURS;
        onClocks[i]! += cos[i % WIDTH]! * Math.cos(angle) + sin[i % WIDTH]! * Math.sin(angle);
      }
    }
    if (parts === "rest") {
      for (let i = 0; i < whole.length; i++) vectors[i]! -= onClocks[i]!;
    } else {
      // The average belongs to no wave and tells no number from another. It stays either way.
      const average = Float32Array.from({ length: WIDTH }, (_, j) =>
        whole.reduce((sum, v, i) => (i % WIDTH === j ? sum + v : sum), 0) / HOURS);
      for (let i = 0; i < whole.length; i++) vectors[i] = average[i % WIDTH]! + onClocks[i]!;
    }
    try {
      return this.#odds();
    } finally {
      vectors.set(whole);
    }
  }
}
