import { describe, expect, test } from "vitest";
import {
  Activation, Adam, argmax, clipGradNorm, Conv2d, crossEntropy, Dropout, Flatten, grad, Linear, MaxPool2d,
  noGrad, ones, Random, Sequential, Tensor, tensor, Transformer, warmupCosine, type Module,
} from "../src/index.ts";

function spiral(perArm: number, rng: Random): { x: Tensor; labels: number[] } {
  const points: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < perArm * 2; i++) {
    const arm = i % 2;
    const t = rng.next();
    const angle = 3.5 * Math.PI * t + arm * Math.PI;
    points.push(t * Math.cos(angle), t * Math.sin(angle));
    labels.push(arm);
  }
  return { x: new Tensor(Float32Array.from(points), [perArm * 2, 2]), labels };
}

function trainSpiral(seed: number): { model: Module; losses: number[]; accuracy: number } {
  const rng = new Random(seed);
  const { x, labels } = spiral(150, rng);
  const model = new Sequential(
    new Linear(2, 24, rng, { activation: "tanh" }), new Activation("tanh"),
    new Linear(24, 24, rng, { activation: "tanh" }), new Activation("tanh"),
    new Linear(24, 2, rng),
  );
  const optimizer = new Adam(model.parameters(), { lr: 0.02 });
  const losses: number[] = [];
  for (let step = 0; step < 500; step++) {
    optimizer.zeroGrad();
    const loss = crossEntropy(model.forward(x), labels);
    loss.backward();
    optimizer.step();
    losses.push(loss.item());
  }
  const guesses = argmax(noGrad(() => model.forward(x)));
  return { model, losses, accuracy: guesses.filter((g, i) => g === labels[i]).length / labels.length };
}

test("a small network untangles two spirals", () => {
  expect(trainSpiral(3).accuracy).toBeGreaterThan(0.98);
});

test("the same seed gives exactly the same run", () => {
  expect(trainSpiral(5).losses).toEqual(trainSpiral(5).losses);
});

test("a convolutional network tells horizontal lines from vertical ones", () => {
  const rng = new Random(2);
  const images = new Float32Array(64 * 8 * 8);
  const labels = Array.from({ length: 64 }, (_, i) => i % 2);
  labels.forEach((vertical, i) => {
    const at = rng.int(8);
    for (let j = 0; j < 8; j++) images[i * 64 + (vertical ? j * 8 + at : at * 8 + j)] = 1;
  });
  const x = new Tensor(images, [64, 8, 8, 1]);
  const model = new Sequential(
    new Conv2d(1, 4, 3, rng, { pad: 1 }), new Activation("relu"), new MaxPool2d(2),
    new Flatten(), new Linear(64, 2, rng),
  );
  const optimizer = new Adam(model.parameters(), { lr: 0.01 });
  for (let step = 0; step < 60; step++) {
    optimizer.zeroGrad();
    crossEntropy(model.forward(x), labels).backward();
    optimizer.step();
  }
  expect([...argmax(model.forward(x))]).toEqual(labels);
});

describe("the transformer", () => {
  const config = { vocabulary: 5, context: 8, width: 16, heads: 2, layers: 1 };

  test("learns to copy from the past", () => {
    const rng = new Random(4);
    const model = new Transformer(config, rng);
    const optimizer = new Adam(model.parameters(), { lr: 0.01 });
    // Each row repeats a random pair, so the third token on can be known only by looking back.
    const batch = (): Int32Array => {
      const rows = new Int32Array(16 * 9);
      for (let r = 0; r < 16; r++) {
        const pair = [rng.int(5), rng.int(5)];
        for (let i = 0; i < 9; i++) rows[r * 9 + i] = pair[i % 2]!;
      }
      return rows;
    };
    for (let step = 0; step < 250; step++) {
      const rows = batch();
      optimizer.zeroGrad();
      crossEntropy(
        model.logits(rows.filter((_, i) => i % 9 < 8), 16),
        rows.filter((_, i) => i % 9 > 0),
      ).backward();
      clipGradNorm(optimizer.parameters, 1);
      optimizer.step();
    }
    expect([...model.generate([3, 1], 6, rng, 0.05)]).toEqual([3, 1, 3, 1, 3, 1]);
    expect(model.attentionFor(Int32Array.of(3, 1, 3, 1))[0]!.shape).toEqual([2, 4, 4]);
  });

  test("never looks ahead", () => {
    const model = new Transformer(config, new Random(9));
    const before = model.logits(Int32Array.of(1, 2, 3, 4), 1).slice(1, 0, 3).data;
    const after = model.logits(Int32Array.of(1, 2, 3, 0), 1).slice(1, 0, 3).data;
    expect(after).toEqual(before);
  });
});

describe("the parts around training", () => {
  test("dropout keeps the average signal, and does nothing in use", () => {
    const layer = new Dropout(0.25, new Random(1));
    const x = ones([20_000]);
    expect(layer.forward(x).mean().item()).toBeCloseTo(1, 1);
    expect(layer.eval().forward(x)).toBe(x);
  });

  test("a saved state restores the same outputs, and a wrong one changes nothing", () => {
    const make = (seed: number): Linear => new Linear(3, 2, new Random(seed));
    const [a, b] = [make(1), make(2)];
    const x = tensor([[1, 2, 3]]);
    b.loadState(a.state());
    expect(b.forward(x).data).toEqual(a.forward(x).data);
    const wrong = { ...make(3).state(), bias: { shape: [5], data: new Float32Array(5) } };
    expect(() => b.loadState(wrong)).toThrow(/"bias" was saved as \[5\]/);
    expect(b.forward(x).data).toEqual(a.forward(x).data);
  });

  test("shared weights are counted once", () => {
    const model = new Transformer({ vocabulary: 10, context: 4, width: 8, heads: 2, layers: 1 }, new Random());
    expect(model.parameterCount()).toBe(10 * 8 + 4 * 8 + 3 * 16 + (8 * 24 + 24) + (8 * 8 + 8) + (8 * 32 + 32) + (32 * 8 + 8));
  });

  test("clipping shortens long gradients and leaves short ones", () => {
    const x = tensor([3, 4], { requiresGrad: true });
    x.square().mul(0.5).sum().backward();
    expect(clipGradNorm([x], 10)).toBe(5);
    expect([...x.grad!.data]).toEqual([3, 4]);
    clipGradNorm([x], 1);
    expect(Math.hypot(...x.grad!.data)).toBeCloseTo(1, 6);
  });

  test("the learning rate warms up, peaks and settles", () => {
    const at = (step: number): number => warmupCosine(step, 1, 10, 110, 0.1);
    expect(at(0)).toBeCloseTo(0.1);
    expect(at(10)).toBeCloseTo(1);
    expect(at(60)).toBeCloseTo(0.55);
    expect(at(500)).toBeCloseTo(0.1);
  });

  test("weights start at a scale that keeps signals alive through twenty layers", () => {
    const rng = new Random(6);
    let x = rng.normalTensor([32, 128]);
    for (let i = 0; i < 20; i++) x = new Linear(128, 128, rng, { activation: "relu" }).forward(x).relu();
    const size = Math.sqrt(x.square().mean().item());
    expect(size).toBeGreaterThan(0.1);
    expect(size).toBeLessThan(10);
  });

  test("an input's own gradient is available, as saliency maps need", () => {
    const x = tensor([[1, 2]], { requiresGrad: true });
    const model = new Linear(2, 1, new Random(1));
    expect(grad(model.forward(x).sum(), [x])[0]!.data).toEqual(model.weight.data);
  });
});

test("the example in the README learns exclusive or", () => {
  const rng = new Random(1);
  const model = new Sequential(new Linear(2, 16, rng), new Activation("tanh"), new Linear(16, 2, rng));
  const optimizer = new Adam(model.parameters(), { lr: 0.01 });
  const x = tensor([[0, 0], [0, 1], [1, 0], [1, 1]]);
  for (let step = 0; step < 500; step++) {
    optimizer.zeroGrad();
    crossEntropy(model.forward(x), [0, 1, 1, 0]).backward();
    optimizer.step();
  }
  expect([...argmax(model.forward(x))]).toEqual([0, 1, 1, 0]);
});
