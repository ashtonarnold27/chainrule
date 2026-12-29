import { describe, expect, test } from "vitest";
import {
  binaryCrossEntropy, concat, conv2d, crossEntropy, grad, hessian, hvp, matmul, max, maxPool2d, mse, noGrad, pad, Random, softplus,
  take, takeRows, tensor, type Shape, type Tensor,
} from "../src/index.ts";
import { checkGradient, worstError } from "./check.ts";

const rng = new Random(7);
const random = (...shape: number[]): Tensor => rng.normalTensor(shape, 1, "f64");
const positive = (...shape: number[]): Tensor => rng.uniformTensor(shape, 0.5, 2, "f64");
/** Values far enough from zero, and from each other, that a nudge crosses no kink. */
const spread = (...shape: number[]): Tensor => {
  const x = random(...shape);
  const order = rng.shuffle(Array.from({ length: x.size }, (_, i) => i));
  order.forEach((at, i) => void (x.data[at] = (i - x.size / 2 + 0.25) * 0.3));
  return x;
};
// Weighting the outputs unevenly means that gradients put in the wrong place are noticed.
const weigh = (t: Tensor): Tensor => {
  const w = t.like(0).detach();
  for (let i = 0; i < w.size; i++) w.data[i] = Math.sin(3 * i + 1);
  return t.mul(w);
};

type Case = [name: string, f: (...xs: Tensor[]) => Tensor, make: () => Tensor[]];
const cases: Case[] = [
  ["add with broadcasting", (a, b) => a!.add(b!), () => [random(2, 3, 4), random(3, 1)]],
  ["sub with broadcasting", (a, b) => a!.sub(b!), () => [random(3), random(2, 1)]],
  ["mul with broadcasting", (a, b) => a!.mul(b!), () => [random(2, 1, 4), random(3, 1)]],
  ["mul by a scalar tensor", (a, b) => a!.mul(b!), () => [random(2, 3), random()]],
  ["div with broadcasting", (a, b) => a!.div(b!), () => [random(2, 3), positive(3)]],
  ["a tensor used twice", (a) => a!.mul(a!).add(a!), () => [random(5)]],
  ["neg", (a) => a!.neg(), () => [random(4)]],
  ["exp", (a) => a!.exp(), () => [random(4)]],
  ["log", (a) => a!.log(), () => [positive(4)]],
  ["sin", (a) => a!.sin(), () => [random(4)]],
  ["cos", (a) => a!.cos(), () => [random(4)]],
  ["tanh", (a) => a!.tanh(), () => [random(4)]],
  ["sigmoid", (a) => a!.sigmoid(), () => [random(4)]],
  ["softplus", (a) => softplus(a!), () => [random(4)]],
  ["gelu", (a) => a!.gelu(), () => [random(6)]],
  ["relu", (a) => a!.relu(), () => [spread(6)]],
  ["pow", (a) => a!.pow(3), () => [random(4)]],
  ["pow, fractional", (a) => a!.pow(-1.5), () => [positive(4)]],
  ["sqrt", (a) => a!.sqrt(), () => [positive(4)]],
  ["sum over an inner axis", (a) => a!.sum(1), () => [random(2, 3, 4)]],
  ["mean over two axes", (a) => a!.mean([0, -1], true), () => [random(2, 3, 4)]],
  ["max", (a) => max(a!, 1), () => [spread(3, 4, 2)]],
  ["reshape", (a) => a!.reshape(-1, 2), () => [random(3, 4)]],
  ["permute", (a) => a!.permute(2, 0, 1), () => [random(2, 3, 4)]],
  ["slice", (a) => a!.slice(1, 1, 3), () => [random(2, 4, 3)]],
  ["pad", (a) => pad(a!, 1, 1, 5), () => [random(2, 3, 2)]],
  ["concat", (a, b) => concat([a!, b!], 1), () => [random(2, 1, 3), random(2, 2, 3)]],
  ["take", (a) => take(a!, Int32Array.of(4, 0, 4), [3]), () => [random(2, 3)]],
  ["takeRows with a repeat", (a) => takeRows(a!, Int32Array.of(2, 0, 2, 1), [2, 2]), () => [random(3, 4)]],
  ["matmul", (a, b) => matmul(a!, b!), () => [random(3, 4), random(4, 2)]],
  ["matmul, A transposed", (a, b) => matmul(a!, b!, true), () => [random(4, 3), random(4, 2)]],
  ["matmul, B transposed", (a, b) => matmul(a!, b!, false, true), () => [random(3, 4), random(2, 4)]],
  ["matmul, both transposed", (a, b) => matmul(a!, b!, true, true), () => [random(4, 3), random(2, 4)]],
  ["matmul, batch by batch", (a, b) => matmul(a!, b!), () => [random(2, 3, 4), random(2, 4, 2)]],
  ["matmul, batch by one", (a, b) => matmul(a!, b!), () => [random(2, 3, 4), random(4, 2)]],
  ["matmul, broadcast batches", (a, b) => matmul(a!, b!), () => [random(2, 1, 3, 4), random(3, 4, 2)]],
  ["softmax", (a) => a!.softmax(), () => [random(3, 4)]],
  ["logSoftmax", (a) => a!.logSoftmax(), () => [random(3, 4)]],
  ["crossEntropy", (a) => crossEntropy(a!, [2, 0, 1]), () => [random(3, 4)]],
  ["binaryCrossEntropy", (a) => binaryCrossEntropy(a!, tensor([1, 0, 1], { dtype: "f64" })), () => [random(3)]],
  ["mse", (a, b) => mse(a!, b!), () => [random(3, 2), random(3, 2)]],
  ["conv2d", (x, w) => conv2d(x!, w!), () => [random(2, 5, 4, 2), random(3, 3, 2, 3)]],
  ["conv2d, padded and strided", (x, w) => conv2d(x!, w!, 2, 1), () => [random(2, 5, 6, 1), random(3, 3, 1, 2)]],
  ["conv2d, padding wider than the kernel", (x, w) => conv2d(x!, w!, 1, 3), () => [random(1, 2, 2, 1), random(2, 2, 1, 1)]],
  ["maxPool2d", (x) => maxPool2d(x!, 2), () => [spread(2, 4, 5, 2)]],
];

describe("every operation's gradient matches a measured one", () => {
  test.each(cases)("%s", (_, f, make) => checkGradient((...xs) => weigh(f(...xs)), make()));
});

describe("every operation's second derivative matches a measured one", () => {
  test.each(cases)("%s", (_, f, make) => {
    const inputs = make();
    // Squaring makes even the linear operations curve, so their rules get exercised twice.
    const curved = (...xs: Tensor[]): Tensor => {
      const y = weigh(f(...xs));
      const [g] = grad(y.add(y.square()).sum(), [xs[0]!], { createGraph: true });
      return weigh(g!);
    };
    checkGradient(curved, inputs, 1e-5);
  });
});

test("third derivatives work too", () => {
  const x = tensor([0.7], { dtype: "f64", requiresGrad: true });
  let y = x.sin();
  for (let i = 0; i < 3; i++) y = grad(y.sum(), [x], { createGraph: true })[0]!;
  expect(y.item()).toBeCloseTo(-Math.cos(0.7), 12);
});

test("the Hessian of a quadratic form is its matrix", () => {
  const a = random(4, 4);
  const symmetric = a.add(a.transpose());
  const f = (x: Tensor): Tensor => matmul(x.reshape(1, 4), matmul(symmetric, x.reshape(4, 1))).mul(0.5).sum();
  const x = random(4);
  expect(worstError(hessian(f, x).data, symmetric.data)).toBeLessThan(1e-12);
  const v = random(4);
  expect(worstError(hvp(f, x, v).data, matmul(symmetric, v.reshape(4, 1)).data)).toBeLessThan(1e-12);
});

test("a linear function has no curvature", () => {
  expect([...hvp((x) => x.mul(3).sum(), random(3), random(3)).data]).toEqual([0, 0, 0]);
});

describe("the graph", () => {
  const leaf = (...values: number[]): Tensor => tensor(values, { requiresGrad: true });

  test("gradients add up over several backward calls", () => {
    const x = leaf(2);
    x.square().sum().backward();
    x.square().sum().backward();
    expect(x.grad!.item()).toBe(8);
  });

  test("grad leaves .grad alone and gives zeros for unused inputs", () => {
    const [x, unused] = [leaf(2), leaf(5, 6)];
    const [gx, gu] = grad(x.square().sum(), [x, unused]);
    expect(gx!.item()).toBe(4);
    expect([...gu!.data]).toEqual([0, 0]);
    expect(x.grad).toBeNull();
  });

  test("grad can stop at a tensor in the middle", () => {
    const x = leaf(3);
    const middle = x.square();
    expect(grad(middle.mul(5).sum(), [middle])[0]!.item()).toBe(5);
  });

  test("nothing is recorded inside noGrad, even after an error", () => {
    const x = leaf(1);
    expect(noGrad(() => x.exp()).node).toBeNull();
    expect(() => noGrad(() => { throw new Error("inside"); })).toThrow("inside");
    expect(x.exp().node).not.toBeNull();
  });

  test("a graph a hundred thousand operations deep does not overflow the stack", () => {
    const x = leaf(1);
    let y = x;
    for (let i = 0; i < 100_000; i++) y = y.add(0);
    y.sum().backward();
    expect(x.grad!.item()).toBe(1);
  });

  test("mistakes are explained", () => {
    expect(() => leaf(1, 2).mul(2).backward()).toThrow(/single number/);
    expect(() => tensor([1]).backward()).toThrow(/requires a gradient/);
    expect(() => leaf(1).exp().track()).toThrow(/leaf/);
    expect(() => tensor([1, 2]).add(tensor([1, 2, 3]))).toThrow("[2] and [3] do not line up");
    expect(() => matmul(random(2, 3), random(2, 3))).toThrow("3 is not 2");
    expect(() => tensor([[1, 2], [3]])).toThrow(/same length/);
    expect(() => tensor([1, 2, 3]).reshape(2, -1)).toThrow(/cannot be reshaped/);
    expect(() => crossEntropy(random(1, 3), [3])).toThrow(/not one of 3/);
    const bad: Shape = [2, 2];
    expect(() => take(random(4), Int32Array.of(0), bad)).toThrow(/do not fill/);
  });
});

test("losses stay finite for hopelessly wrong, overconfident answers", () => {
  expect(crossEntropy(tensor([[1000, -1000]]), [1]).item()).toBe(2000);
  expect(binaryCrossEntropy(tensor([1000]), tensor([0])).item()).toBe(1000);
});
