import { causalMask, permute, softmax } from "../ops/index.ts";
import { matmul } from "../ops/linalg.ts";
import type { Random } from "../random.ts";
import { Tensor } from "../tensor.ts";
import { noGrad } from "../autograd.ts";
import { Embedding, LayerNorm, Linear } from "./layers.ts";
import { Module } from "./module.ts";

export interface TransformerConfig {
  vocabulary: number;
  /** How many tokens the model can look back over. */
  context: number;
  width: number;
  heads: number;
  layers: number;
}

/**
 * Masked multi-head self-attention. Each position asks a question (query), every earlier
 * position offers a label (key) and some content (value), and the answer is the content
 * weighted by how well each label fits the question.
 */
export class SelfAttention extends Module {
  /** Queries, keys and values come out of one matrix, side by side. */
  project: Linear;
  output: Linear;
  readonly heads: number;
  /** When set, `forward` leaves its weights [batch, heads, to, from] in `pattern`. */
  capture = false;
  pattern: Tensor | null = null;

  constructor({ width, heads, layers }: TransformerConfig, rng: Random) {
    super();
    if (width % heads !== 0) throw new RangeError(`A width of ${width} does not split into ${heads} heads.`);
    this.heads = heads;
    this.project = new Linear(width, 3 * width, rng, { std: 0.02 });
    // Every block adds to the same running sum, so its share starts smaller the more there are.
    this.output = new Linear(width, width, rng, { std: 0.02 / Math.sqrt(2 * layers) });
  }

  forward(x: Tensor): Tensor {
    const [batch, length, width] = x.shape as [number, number, number];
    const size = width / this.heads;
    const all = permute(this.project.forward(x).reshape(batch, length, 3, this.heads, size), [2, 0, 3, 1, 4]);
    const [q, k, v] = [0, 1, 2].map((i) => all.slice(0, i, i + 1).reshape(batch, this.heads, length, size));
    const scores = matmul(q!, k!, false, true).mul(1 / Math.sqrt(size));
    const weights = softmax(scores.add(causalMask(length)));
    if (this.capture) this.pattern = weights.detach();
    const mixed = permute(matmul(weights, v!), [0, 2, 1, 3]).reshape(batch, length, width);
    return this.output.forward(mixed);
  }
}

export class TransformerBlock extends Module {
  attentionNorm: LayerNorm;
  attention: SelfAttention;
  mlpNorm: LayerNorm;
  expand: Linear;
  contract: Linear;

  constructor(config: TransformerConfig, rng: Random) {
    super();
    const { width, layers } = config;
    this.attentionNorm = new LayerNorm(width);
    this.attention = new SelfAttention(config, rng);
    this.mlpNorm = new LayerNorm(width);
    this.expand = new Linear(width, 4 * width, rng, { std: 0.02 });
    this.contract = new Linear(4 * width, width, rng, { std: 0.02 / Math.sqrt(2 * layers) });
  }

  forward(x: Tensor): Tensor {
    const heard = x.add(this.attention.forward(this.attentionNorm.forward(x)));
    return heard.add(this.contract.forward(this.expand.forward(this.mlpNorm.forward(heard)).gelu()));
  }
}

/** A small GPT: predicts the next token from the ones before it. */
export class Transformer extends Module {
  tokens: Embedding;
  positions: Embedding;
  blocks: TransformerBlock[];
  norm: LayerNorm;
  readonly config: TransformerConfig;

  constructor(config: TransformerConfig, rng: Random) {
    super();
    this.config = config;
    this.tokens = new Embedding(config.vocabulary, config.width, rng);
    this.positions = new Embedding(config.context, config.width, rng);
    this.blocks = Array.from({ length: config.layers }, () => new TransformerBlock(config, rng));
    this.norm = new LayerNorm(config.width);
  }

  /** Scores for the next token at every position: [batch, length, vocabulary]. */
  logits(ids: Int32Array, batch: number): Tensor {
    const length = ids.length / batch;
    if (!Number.isInteger(length) || length > this.config.context) {
      throw new RangeError(`${ids.length} tokens do not make ${batch} rows of at most ${this.config.context}.`);
    }
    const places = Int32Array.from({ length }, (_, i) => i);
    let x = this.tokens.lookup(ids, [batch, length]).add(this.positions.lookup(places, [length]));
    for (const block of this.blocks) x = block.forward(x);
    // The table that reads tokens in also scores them on the way out: fewer weights, better results.
    return matmul(this.norm.forward(x), this.tokens.weight, false, true);
  }

  forward(x: Tensor): Tensor {
    return this.logits(Int32Array.from(x.data), x.shape[0]!);
  }

  /** Writes on from `prompt`, one token at a time. A higher temperature takes more risks. */
  *generate(prompt: readonly number[], count: number, rng: Random, temperature = 0.8): Generator<number> {
    const written = [...prompt];
    for (let i = 0; i < count; i++) {
      const seen = Int32Array.from(written.slice(-this.config.context));
      const probabilities = noGrad(() => {
        const scores = this.logits(seen, 1);
        const last = scores.slice(1, seen.length - 1, seen.length);
        return last.mul(1 / Math.max(temperature, 0.01)).softmax().data;
      });
      const token = rng.choice(probabilities);
      written.push(token);
      yield token;
    }
  }

  /** Runs `ids` once and returns each layer's attention, [heads, length, length]. */
  attentionFor(ids: Int32Array): Tensor[] {
    const layers = this.blocks.map((b) => b.attention);
    for (const layer of layers) layer.capture = true;
    try {
      noGrad(() => this.logits(ids, 1));
      return layers.map((l) => new Tensor(l.pattern!.data, l.pattern!.shape.slice(1)));
    } finally {
      for (const layer of layers) {
        layer.capture = false;
        layer.pattern = null;
      }
    }
  }
}
