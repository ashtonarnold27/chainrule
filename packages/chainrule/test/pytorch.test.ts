import { describe, expect, test } from "vitest";
import {
  Adam, conv2d, crossEntropy, maxPool2d, Random, RMSProp, SGD, Tensor, Transformer, type Optimizer,
} from "../src/index.ts";
import { worstError } from "./check.ts";
import fixture from "./pytorch.fixture.json" with { type: "json" };

interface Saved {
  shape: number[];
  data: number[];
}
const load = ({ shape, data }: Saved): Tensor => new Tensor(Float64Array.from(data), shape);

describe(`agrees with PyTorch ${fixture.torch}`, () => {
  test("convolution, relu, pooling and cross-entropy", () => {
    const { inputs, loss, grads } = fixture.convolution;
    const [x, w, b] = [load(inputs.x).track(), load(inputs.w).track(), load(inputs.b).track()];
    const y = maxPool2d(conv2d(x, w, 2, 1).add(b).relu(), 2);
    const mine = crossEntropy(y.reshape(2, -1), [1, 3]);
    mine.backward();
    expect(mine.item()).toBeCloseTo(loss, 10);
    expect(worstError(x.grad!.data, grads.x.data)).toBeLessThan(1e-9);
    expect(worstError(w.grad!.data, grads.w.data)).toBeLessThan(1e-9);
    expect(worstError(b.grad!.data, grads.b.data)).toBeLessThan(1e-9);
  });

  test("a whole transformer: the loss and the gradient of every parameter", () => {
    const { config, ids, targets, parameters, loss, grads } = fixture.transformer;
    const model = new Transformer(config, new Random());
    // The model is made in 32 bits. Swap in 64-bit weights to compare more digits.
    const names = [...model.namedParameters().keys()];
    expect(names.toSorted()).toEqual(Object.keys(parameters).toSorted());
    for (const [name, saved] of Object.entries(parameters)) {
      const path = name.split(".");
      const last = path.pop()!;
      const owner = path.reduce<any>((at, key) => at[key], model);
      owner[last] = load(saved).track();
    }
    const mine = crossEntropy(model.logits(Int32Array.from(ids), 3), targets);
    mine.backward();
    expect(mine.item()).toBeCloseTo(loss, 10);
    for (const [name, p] of model.namedParameters()) {
      expect(worstError(p.grad!.data, (grads as Record<string, Saved>)[name]!.data), name).toBeLessThan(1e-9);
    }
  });

  const makers: Record<keyof typeof fixture.optimizers.ends, (p: Tensor[]) => Optimizer> = {
    sgd: (p) => new SGD(p, { lr: 0.05 }),
    momentum: (p) => new SGD(p, { lr: 0.02, momentum: 0.9, weightDecay: 0.01 }),
    nesterov: (p) => new SGD(p, { lr: 0.02, momentum: 0.9, nesterov: true }),
    rmsprop: (p) => new RMSProp(p, { lr: 0.02 }),
    adam: (p) => new Adam(p, { lr: 0.05 }),
    adamw: (p) => new Adam(p, { lr: 0.05, weightDecay: 0.1 }),
  };
  test.each(Object.entries(makers))("25 steps of %s", (name, make) => {
    const { start, target, ends } = fixture.optimizers;
    const w = load(start).track();
    const goal = load(target);
    const optimizer = make([w]);
    for (let i = 0; i < 25; i++) {
      optimizer.zeroGrad();
      w.sin().mul(w).add(w.sub(goal).square()).sum().backward();
      optimizer.step();
    }
    expect(worstError(w.data, ends[name as keyof typeof ends].data)).toBeLessThan(1e-9);
  });
});
