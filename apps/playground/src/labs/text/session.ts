import {
  Adam, clipGradNorm, Crew, crossEntropy, noGrad, Random, Transformer, warmupCosine, type Task,
} from "chainrule";
import { History, type HistoryView } from "../../engine/history.ts";
import { nobody, SHARDS, type Session } from "../../engine/protocol.ts";
import { pack, unpack } from "../../engine/trained.ts";

export interface TextConfig {
  text: string;
  seed: number;
}

export type TextCommand = { prompt: string } | { temperature: number } | { again: true };

export interface TextFrame {
  /** What it is writing now, and earlier pieces, with the steps at which each was begun and ended. */
  writing: Piece;
  earlier: Piece[];
  /** The text being examined. Characters the training text never used are dropped. */
  prompt: string;
  /** attention[layer][head]: how much position `to` looks at `from`, at [to * length + from]. */
  attention: Float32Array[][];
  /** The likeliest characters to follow each position of the prompt. */
  next: { char: string; probability: number }[][];
  history: HistoryView;
  /** The loss of guessing every character equally often, and of guessing by frequency alone. */
  uniform: number;
  frequency: number;
  vocabulary: number;
  parameters: number;
}

export interface Piece {
  from: number;
  to: number;
  text: string;
}

export const CONTEXT = 48;
const BATCH = 12;
const PIECE = 160;

/**
 * Of all pieces, latest first, the latest and then ones about half as far along each time. Six of
 * them reach from the first scribbles to now.
 */
export function milestones(pieces: readonly Piece[]): Piece[] {
  const kept = pieces.slice(0, 1);
  for (const [i, piece] of pieces.entries()) {
    if (i === 0) continue;
    if (piece.from <= kept.at(-1)!.from * 0.55 || i === pieces.length - 1) kept.push(piece);
    else if (i < pieces.length - 1 && pieces[i + 1]!.from < kept.at(-1)!.from * 0.4) kept.push(piece);
  }
  return kept;
}

/** Pieces of text, and for each character the one that follows it. */
export interface TextShard {
  x: Int32Array;
  y: Int32Array;
}

const build = (vocabulary: number, rng: Random): Transformer =>
  new Transformer({ vocabulary, context: CONTEXT, width: 64, heads: 4, layers: 2 }, rng);

function taskOf(model: Transformer): Task<TextShard> {
  return {
    parameters: model.parameters(),
    loss: ({ x, y }) => crossEntropy(model.logits(x, x.length / CONTEXT), y),
  };
}

/** The same work for a helper, which gets its weights with every batch. */
export const textTask = (vocabulary: number): Task<TextShard> => taskOf(build(vocabulary, new Random()));

export class TextSession implements Session<TextFrame, TextCommand> {
  readonly limit = 4000;
  readonly #characters: string[];
  readonly #codes: Map<string, number>;
  readonly #train: Int32Array;
  readonly #test: Int32Array;
  readonly #rng: Random;
  /** Separate, so that looking at the network does not change how it trains. */
  readonly #writer: Random;
  readonly #model: Transformer;
  readonly #task: Task<TextShard>;
  readonly #crew: Crew<TextShard>;
  readonly #optimizer: Adam;
  readonly #history = new History(["train", "test"], 300);
  readonly #uniform: number;
  readonly #frequency: number;
  readonly #parameters: number;
  #prompt = "";
  #temperature = 0.7;
  #writing: Piece = { from: 0, to: 0, text: "" };
  #earlier: Piece[] = [];
  #steps = 0;
  #smooth = NaN;
  #testLoss = NaN;

  constructor({ text, seed }: TextConfig, hire = nobody) {
    this.#characters = [...new Set(text)].toSorted();
    this.#codes = new Map(this.#characters.map((c, i) => [c, i]));
    const ids = this.#encode(text);
    if (ids.length < 20 * CONTEXT) throw new Error("The text is too short to learn from.");
    // The last tenth is held back, to tell learning the language from learning the text by heart.
    const cut = Math.floor(ids.length * 0.9);
    this.#train = ids.slice(0, cut);
    this.#test = ids.slice(cut);
    this.#rng = new Random(seed);
    this.#writer = new Random(seed + 1);
    this.#model = build(this.#characters.length, this.#rng);
    this.#task = taskOf(this.#model);
    this.#crew = new Crew(this.#task, hire("text", this.#characters.length));
    this.#parameters = this.#model.parameterCount();
    this.#optimizer = new Adam(this.#model.parameters(), { lr: 0, beta2: 0.99, weightDecay: 0.01 });
    this.#uniform = Math.log(this.#characters.length);
    const counts = new Map<number, number>();
    for (const id of ids) counts.set(id, (counts.get(id) ?? 0) + 1);
    this.#frequency = [...counts.values()].reduce((h, n) => h - (n / ids.length) * Math.log(n / ids.length), 0);
  }

  async step(): Promise<void> {
    this.#optimizer.lr = warmupCosine(this.#steps, 4e-3, 50, this.limit, 4e-4);
    const shards = Array.from({ length: SHARDS }, () => this.#pick(this.#train, BATCH / SHARDS));
    const loss = await this.#crew.gradients(shards);
    clipGradNorm(this.#optimizer.parameters, 1);
    this.#optimizer.step();
    this.#smooth = this.#steps === 0 ? loss : 0.95 * this.#smooth + 0.05 * loss;
    if (this.#steps % 10 === 0) {
      const test = noGrad(() => this.#task.loss(this.#pick(this.#test, BATCH))).item();
      this.#testLoss = this.#steps === 0 ? test : 0.8 * this.#testLoss + 0.2 * test;
      this.#history.add(this.#steps, { train: this.#smooth, test: this.#testLoss });
    }
    this.#steps++;
  }

  /** The average surprise over the whole text held back from training. */
  judge(): number {
    const windows = Math.floor((this.#test.length - 1) / CONTEXT);
    let total = 0;
    for (let i = 0; i < windows; i++) {
      const at = i * CONTEXT;
      total += noGrad(() => this.#task.loss({
        x: this.#test.slice(at, at + CONTEXT), y: this.#test.slice(at + 1, at + CONTEXT + 1),
      })).item();
    }
    return total / windows;
  }

  save(exact = false): Uint8Array {
    return pack(this.#model, this.#steps, this.#history, exact);
  }

  load(file: Uint8Array): number {
    this.#steps = unpack(file, this.#model, this.#history);
    this.#writing = { from: this.#steps, to: this.#steps, text: "" };
    return this.#steps;
  }

  tell(command: TextCommand): void {
    if ("prompt" in command) this.#prompt = command.prompt;
    else if ("temperature" in command) this.#temperature = command.temperature;
    else this.#writing = { from: this.#steps, to: this.#steps, text: "" };
  }

  /** A piece is finished even while training is paused. The next one waits for a network that has learned more. */
  get busy(): boolean {
    return this.#writing.text.length < PIECE;
  }

  frame(): TextFrame {
    this.#write(4);
    const prompt = [...this.#prompt].filter((c) => this.#codes.has(c)).slice(-CONTEXT);
    const ids = this.#encode(prompt.join(""));
    const looked = ids.length > 0 ? this.#examine(ids) : { attention: [], next: [] };
    return {
      ...looked,
      prompt: prompt.join(""),
      writing: { ...this.#writing },
      earlier: [...this.#earlier],
      history: this.#history.view(),
      uniform: this.#uniform,
      frequency: this.#frequency,
      vocabulary: this.#characters.length,
      parameters: this.#parameters,
    };
  }

  #encode(text: string): Int32Array {
    return Int32Array.from([...text].map((c) => this.#codes.get(c)!));
  }

  /** Random windows, each to predict its own next characters. */
  #pick(ids: Int32Array, rows: number): TextShard {
    const x = new Int32Array(rows * CONTEXT);
    const y = new Int32Array(rows * CONTEXT);
    for (let row = 0; row < rows; row++) {
      const at = this.#rng.int(ids.length - CONTEXT);
      x.set(ids.subarray(at, at + CONTEXT), row * CONTEXT);
      y.set(ids.subarray(at + 1, at + CONTEXT + 1), row * CONTEXT);
    }
    return { x, y };
  }

  #write(count: number): void {
    if (!this.busy) {
      if (this.#writing.to === this.#steps) return;
      this.#earlier = milestones([this.#writing, ...this.#earlier]);
      this.#writing = { from: this.#steps, to: this.#steps, text: "" };
    }
    // A newline is what starts a line in the training text, so it makes a neutral beginning.
    const start = this.#codes.get("\n") ?? 0;
    const ids = [start, ...this.#encode(this.#writing.text)];
    for (const id of this.#model.generate(ids, count, this.#writer, this.#temperature)) {
      this.#writing = { ...this.#writing, to: this.#steps, text: this.#writing.text + this.#characters[id] };
    }
  }

  #examine(ids: Int32Array): Pick<TextFrame, "attention" | "next"> {
    const length = ids.length;
    const attention = this.#model.attentionFor(ids).map((t) =>
      Array.from({ length: t.shape[0]! }, (_, head) =>
        t.data.slice(head * length * length, (head + 1) * length * length) as Float32Array),
    );
    const odds = noGrad(() => this.#model.logits(ids, 1).softmax()).data;
    const size = this.#characters.length;
    const next = Array.from({ length }, (_, i) =>
      Array.from(odds.subarray(i * size, (i + 1) * size), (probability, c) => ({ char: this.#characters[c]!, probability }))
        .toSorted((a, b) => b.probability - a.probability)
        .slice(0, 5),
    );
    return { attention, next };
  }
}
