import {
  Adam, clipGradNorm, Crew, crossEntropy, noGrad, Random, takeRows, Transformer, warmupCosine, type Task,
} from "chainrule";
import { History, type HistoryView } from "../../engine/history.ts";
import { nobody, SHARDS, type Session } from "../../engine/protocol.ts";
import { pack, unpack } from "../../engine/trained.ts";

export interface LookupConfig {
  layers: number;
  seed: number;
}

export interface HeadId {
  layer: number;
  head: number;
}

/** What to look at: some letters, and the heads to leave out while answering. */
export interface LookupCommand {
  text: string;
  removed: HeadId[];
}

export interface LookupFrame {
  text: string;
  /** attention[layer][head]: how much position `to` looks at `from`, at [to * length + from]. */
  attention: Float32Array[][];
  /** The likeliest next letter after each position. */
  guesses: { letter: string; probability: number }[];
  /** How much each head looks at the letter just before, and at what came next last time. */
  jobs: { previous: number; lookup: number }[][];
  /** On rows it has never seen, where they repeat, without the removed heads. */
  surprise: number;
  right: number;
  history: HistoryView;
}

export const LETTERS = 26;
export const CONTEXT = 32;
export const HEADS = 4;
export const LIMIT = 3000;
const BATCH = 32;
const EXAMINED = 24;
const REFRESH = 10;

/**
 * `length` random tokens that start repeating after `period` places. Each row has its own period, so
 * that always looking the same number of places back is no help.
 */
export function repeatingRow(rng: Random, vocabulary: number, length: number): { tokens: number[]; period: number } {
  const period = 6 + rng.int(15);
  const tokens: number[] = [];
  for (let i = 0; i < length; i++) tokens.push(i < period ? rng.int(vocabulary) : tokens[i - period]!);
  return { tokens, period };
}

interface LookupShard {
  ids: Int32Array;
  /** The places where a row repeats itself, and what follows there. Nothing else can be predicted. */
  places: Int32Array;
  wanted: Int32Array;
}

const build = (layers: number, rng: Random): Transformer =>
  new Transformer({ vocabulary: LETTERS, context: CONTEXT, width: 48, heads: HEADS, layers }, rng);

function taskOf(model: Transformer): Task<LookupShard> {
  return {
    parameters: model.parameters(),
    loss({ ids, places, wanted }) {
      const logits = model.logits(ids, ids.length / CONTEXT).reshape(ids.length, LETTERS);
      return crossEntropy(takeRows(logits, places, [places.length]), wanted);
    },
  };
}

/** The same work for a helper, which gets its weights with every batch. */
export const lookupTask = (layers: number): Task<LookupShard> => taskOf(build(layers, new Random()));

export class LookupSession implements Session<LookupFrame, LookupCommand> {
  readonly limit = LIMIT;
  readonly #rng: Random;
  readonly #model: Transformer;
  readonly #crew: Crew<LookupShard>;
  readonly #optimizer: Adam;
  readonly #history = new History(["surprise"], 300);
  readonly #examined: { ids: Int32Array; periods: number[]; next: Int32Array };
  #look: LookupCommand = { text: "", removed: [] };
  #steps = 0;
  #seen = -1;
  #frame: Omit<LookupFrame, "history"> | null = null;

  constructor({ layers, seed }: LookupConfig, hire = nobody) {
    this.#rng = new Random(seed);
    this.#model = build(layers, this.#rng);
    const task = taskOf(this.#model);
    this.#crew = new Crew(task, hire("lookup", layers));
    this.#optimizer = new Adam(task.parameters, { lr: 0, beta2: 0.99, weightDecay: 0.01 });
    const fresh = new Random(1000);
    const rows = Array.from({ length: EXAMINED }, () => repeatingRow(fresh, LETTERS, CONTEXT + 1));
    this.#examined = {
      ids: Int32Array.from(rows.flatMap((r) => r.tokens.slice(0, CONTEXT))),
      next: Int32Array.from(rows.flatMap((r) => r.tokens.slice(1))),
      periods: rows.map((r) => r.period),
    };
  }

  async step(): Promise<void> {
    this.#optimizer.lr = warmupCosine(this.#steps, 3e-3, 100, LIMIT, 3e-4);
    if (this.#steps % 10 === 0) this.#history.add(this.#steps, { surprise: this.#examine([]).surprise });
    await this.#crew.gradients(Array.from({ length: SHARDS }, () => this.#shard(BATCH / SHARDS)));
    clipGradNorm(this.#optimizer.parameters, 1);
    this.#optimizer.step();
    this.#steps++;
  }

  save(exact = false): Uint8Array {
    return pack(this.#model, this.#steps, this.#history, exact);
  }

  load(file: Uint8Array): number {
    this.#steps = unpack(file, this.#model, this.#history);
    this.#seen = -1;
    return this.#steps;
  }

  tell(command: LookupCommand): void {
    this.#look = command;
    this.#seen = -1;
  }

  frame(): LookupFrame {
    if (!this.#frame || this.#seen < 0 || this.#steps - this.#seen >= REFRESH || this.#steps === LIMIT) {
      this.#seen = this.#steps;
      this.#frame = { ...this.#read(), ...this.#examine(this.#look.removed) };
    }
    return { ...this.#frame, history: this.#history.view() };
  }

  #shard(rows: number): LookupShard {
    const ids = new Int32Array(rows * CONTEXT);
    const places: number[] = [];
    const wanted: number[] = [];
    for (let r = 0; r < rows; r++) {
      const { tokens, period } = repeatingRow(this.#rng, LETTERS, CONTEXT + 1);
      ids.set(tokens.slice(0, CONTEXT), r * CONTEXT);
      for (let i = period; i < CONTEXT; i++) {
        places.push(r * CONTEXT + i);
        wanted.push(tokens[i + 1]!);
      }
    }
    return { ids, places: Int32Array.from(places), wanted: Int32Array.from(wanted) };
  }

  /** Runs the network without some of its heads. Training always uses them all. */
  #run(ids: Int32Array, rows: number, removed: readonly HeadId[]): { odds: Float32Array; patterns: Float32Array[] } {
    const layers = this.#model.blocks.map((b) => b.attention);
    layers.forEach((attention, layer) => {
      attention.capture = true;
      attention.muted = removed.filter((r) => r.layer === layer).map((r) => r.head);
    });
    try {
      const odds = noGrad(() => this.#model.logits(ids, rows).softmax()).data as Float32Array;
      return { odds, patterns: layers.map((l) => l.pattern!.data as Float32Array) };
    } finally {
      for (const attention of layers) Object.assign(attention, { capture: false, pattern: null, muted: [] });
    }
  }

  #examine(removed: readonly HeadId[]): Pick<LookupFrame, "surprise" | "right" | "jobs"> {
    const { ids, next, periods } = this.#examined;
    const { odds, patterns } = this.#run(ids, EXAMINED, removed);
    const jobs = patterns.map(() => Array.from({ length: HEADS }, () => ({ previous: 0, lookup: 0 })));
    let [surprise, right, count] = [0, 0, 0];
    periods.forEach((period, row) => {
      for (let i = period; i < CONTEXT; i++) {
        const at = (row * CONTEXT + i) * LETTERS;
        const answer = odds.subarray(at, at + LETTERS);
        const p = answer[next[row * CONTEXT + i]!]!;
        surprise -= Math.log(Math.max(p, 1e-12));
        right += Number(p === Math.max(...answer));
        count++;
        patterns.forEach((pattern, layer) =>
          jobs[layer]!.forEach((job, head) => {
            const from = ((row * HEADS + head) * CONTEXT + i) * CONTEXT;
            job.previous += pattern[from + i - 1]!;
            job.lookup += pattern[from + i - period + 1]!;
          }));
      }
    });
    for (const job of jobs.flat()) {
      job.previous /= count;
      job.lookup /= count;
    }
    return { surprise: surprise / count, right: right / count, jobs };
  }

  /** Reads the letters that the person typed. */
  #read(): Pick<LookupFrame, "text" | "attention" | "guesses"> {
    const { text, removed } = this.#look;
    const ids = Int32Array.from(text, (c) => c.charCodeAt(0) - 65);
    const n = ids.length;
    if (n === 0) return { text, attention: [], guesses: [] };
    const { odds, patterns } = this.#run(ids, 1, removed);
    return {
      text,
      attention: patterns.map((p) => Array.from({ length: HEADS }, (_, h) => p.slice(h * n * n, (h + 1) * n * n))),
      guesses: Array.from({ length: n }, (_, i) => {
        const answer = odds.subarray(i * LETTERS, (i + 1) * LETTERS);
        const probability = Math.max(...answer);
        return { letter: String.fromCharCode(65 + answer.indexOf(probability)), probability };
      }),
    };
  }
}

/** Letters only, in capitals, and no more than fit. */
export const clean = (text: string): string => text.toUpperCase().replaceAll(/[^A-Z]/g, "").slice(0, CONTEXT);
