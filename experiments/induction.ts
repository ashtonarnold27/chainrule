// When does a small transformer learn to look up what followed last time? See docs/experiments.md.
import { Adam, clipGradNorm, crossEntropy, logSoftmax, noGrad, Random, takeRows, Transformer, warmupCosine } from "../packages/chainrule/src/index.ts";
import { round, study } from "./pool.ts";

const [VOCABULARY, CONTEXT, BATCH, STEPS] = [24, 32, 32, 3000];

/** Random tokens that start repeating after `period` places. A new period per row, so that counting places is no help. */
function row(rng: Random): { tokens: number[]; period: number } {
  const period = 6 + rng.int(15);
  const tokens: number[] = [];
  for (let i = 0; i <= CONTEXT; i++) tokens.push(i < period ? rng.int(VOCABULARY) : tokens[i - period]!);
  return { tokens, period };
}

const configs = [1, 2].flatMap((layers) => [1, 2, 3, 4, 5].map((seed) => ({ layers, seed })));

await study(import.meta.url, configs, ({ layers, seed }) => {
  const rng = new Random(seed);
  const model = new Transformer({ vocabulary: VOCABULARY, context: CONTEXT, width: 48, heads: 4, layers }, rng);
  const optimizer = new Adam(model.parameters(), { lr: 0, beta2: 0.99, weightDecay: 0.01 });
  const examined = Array.from({ length: 24 }, ((r) => () => row(r))(new Random(1000)));

  /** Average surprise where the row repeats itself, and how much each head looks at what came next last time. */
  const examine = (): { loss: number; heads: number[]; previous: number[] } => {
    let [loss, count] = [0, 0];
    const heads = new Array<number>(layers * 4).fill(0);
    const previous = new Array<number>(layers * 4).fill(0);
    for (const { tokens, period } of examined) {
      const ids = Int32Array.from(tokens.slice(0, CONTEXT));
      const logs = noGrad(() => logSoftmax(model.logits(ids, 1))).data;
      const attention = model.attentionFor(ids);
      for (let i = period; i < CONTEXT; i++) {
        loss -= logs[i * VOCABULARY + tokens[i + 1]!]!;
        count++;
        attention.forEach((t, layer) => {
          for (let h = 0; h < 4; h++) {
            const from = (h * CONTEXT + i) * CONTEXT;
            heads[layer * 4 + h]! += t.data[from + i - period + 1]!;
            previous[layer * 4 + h]! += t.data[from + i - 1]!;
          }
        });
      }
    }
    return { loss: loss / count, heads: heads.map((h) => round(h / count)), previous: previous.map((h) => round(h / count)) };
  };

  const curve: { step: number; loss: number; lookup: number }[] = [];
  for (let step = 0; step <= STEPS; step++) {
    if (step % (step < 600 ? 25 : 100) === 0) {
      const { loss, heads } = examine();
      curve.push({ step, loss: round(loss), lookup: round(Math.max(...heads)) });
    }
    if (step === STEPS) break;
    const rows = Array.from({ length: BATCH }, () => row(rng));
    // Only the repeating part can be predicted, so only that part is scored.
    const places: number[] = [];
    const wanted: number[] = [];
    rows.forEach(({ tokens, period }, r) => {
      for (let i = period; i < CONTEXT; i++) {
        places.push(r * CONTEXT + i);
        wanted.push(tokens[i + 1]!);
      }
    });
    optimizer.lr = warmupCosine(step, 3e-3, 100, STEPS, 3e-4);
    optimizer.zeroGrad();
    const logits = model.logits(Int32Array.from(rows.flatMap((r) => r.tokens.slice(0, CONTEXT))), BATCH);
    const scored = takeRows(logits.reshape(BATCH * CONTEXT, VOCABULARY), Int32Array.from(places), [places.length]);
    crossEntropy(scored, wanted).backward();
    clipGradNorm(optimizer.parameters, 1);
    optimizer.step();
  }
  const { heads, previous } = examine();
  // What is lost without each head? Its share of the output matrix is set to zero for a moment.
  const without = model.blocks.flatMap(({ attention }) => {
    const weights = attention.output.weight.data;
    const share = weights.length / 4;
    return [0, 1, 2, 3].map((h) => {
      const kept = weights.slice(h * share, (h + 1) * share);
      weights.fill(0, h * share, (h + 1) * share);
      const { loss } = examine();
      weights.set(kept, h * share);
      return round(loss);
    });
  });
  return { heads, previous, without, curve };
});
