import { expect, test } from "vitest";
import { Adam, ANY, FlowModel, Random, Tensor, warmupCosine, WeightAverage } from "../src/index.ts";

/** Trains on examples drawn by `draw`, which also gives each one's label. */
function train(classes: number, steps: number, draw: (rng: Random) => { value: number; label: number }): FlowModel {
  const rng = new Random(1);
  const model = new FlowModel({ size: 1, classes, width: 32, blocks: 2 }, rng);
  const optimizer = new Adam(model.parameters(), { lr: 0 });
  const average = new WeightAverage(optimizer.parameters);
  for (let step = 0; step < steps; step++) {
    const batch = Array.from({ length: 256 }, () => draw(rng));
    optimizer.lr = warmupCosine(step, 0.01, 20, steps, 1e-4);
    optimizer.zeroGrad();
    model.loss(new Tensor(Float32Array.from(batch, (b) => b.value), [256, 1]), batch.map((b) => b.label), rng).backward();
    optimizer.step();
    average.update();
  }
  return model.loadState(average.use(() => model.state()));
}

const spread = (values: ArrayLike<number>): { mean: number; deviation: number } => {
  const all = Array.from(values);
  const mean = all.reduce((a, b) => a + b) / all.length;
  return { mean, deviation: Math.sqrt(all.reduce((s, v) => s + (v - mean) ** 2, 0) / all.length) };
};

test("learns the flow that theory gives for a bell curve", () => {
  const [mean, deviation] = [1.5, 0.5];
  const model = train(0, 600, (rng) => ({ value: mean + deviation * rng.normal(), label: ANY }));
  // With normal noise and normal examples, the best guess of the example from a spot x has a formula.
  for (const t of [0.1, 0.5, 0.8]) {
    for (const z of [-1, 0, 1]) {
      const variance = (1 - t) ** 2 + (t * deviation) ** 2;
      const x = t * mean + z * Math.sqrt(variance);
      const best = mean + ((t * deviation ** 2) / variance) * (x - t * mean);
      const guess = model.predict(new Tensor(Float32Array.of(x), [1, 1]), [t], [ANY]).item();
      expect(Math.abs(guess - best), `at time ${t}, spot ${x}`).toBeLessThan(0.12);
    }
  }
  const noise = new Random(2).normalTensor([2000, 1]);
  const stages = [...model.sample(noise, new Int32Array(2000).fill(ANY), { steps: 20 })];
  expect(stages).toHaveLength(21);
  expect(stages[0]!.data).toEqual(noise.data);
  const made = spread(stages.at(-1)!.data);
  expect(made.mean).toBeCloseTo(mean, 0);
  expect(Math.abs(made.deviation - deviation)).toBeLessThan(0.1);
  // One step can only reach the average: all variety is lost.
  const hasty = spread([...model.sample(noise, new Int32Array(2000).fill(ANY), { steps: 1 })].at(-1)!.data);
  expect(hasty.deviation).toBeLessThan(0.15);
});

test("makes what is asked for, and anything when nothing is", () => {
  const model = train(2, 500, (rng) => {
    const label = rng.int(2);
    return { value: (label ? 2 : -2) + 0.2 * rng.normal(), label };
  });
  const noise = new Random(3).normalTensor([400, 1]);
  const make = (label: number, guidance: number): Float32Array | Float64Array =>
    [...model.sample(noise, new Int32Array(400).fill(label), { guidance })].at(-1)!.data;
  expect(make(1, 1).every((v) => v > 0)).toBe(true);
  expect(make(0, 1).every((v) => v < 0)).toBe(true);
  const free = make(ANY, 1).filter((v) => v > 0).length / 400;
  expect(free).toBeGreaterThan(0.35);
  expect(free).toBeLessThan(0.65);
  // Without guidance the label has no say.
  expect(make(1, 0)).toEqual(make(ANY, 1));
  expect(() => make(2, 1)).toThrow(/no class 2/);
});

test("the way ahead points from where it is to where it is going", () => {
  const model = new FlowModel({ size: 3, classes: 0, width: 8, blocks: 1 }, new Random(1));
  const x = new Random(2).normalTensor([2, 3]);
  const ahead = model.predict(x, [0.75, 0.75], [ANY, ANY]);
  const v = model.velocity(x, 0.75, [ANY, ANY]);
  v.data.forEach((value, i) => expect(value).toBeCloseTo((ahead.data[i]! - x.data[i]!) * 4, 4));
});
