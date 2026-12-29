import { record } from "../autograd.ts";
import { mapWithWasm } from "../backend/wasm.ts";
import { broadcastShape, sameShape, show, sizeOf } from "../shape.ts";
import { Tensor, type Data } from "../tensor.ts";
import { broadcastTo, sumTo } from "./movement.ts";

/** An array of zeros in the wider precision of the operands. */
export function allocate(n: number, ...like: Tensor[]): Data {
  return like.some((t) => t.data instanceof Float64Array) ? new Float64Array(n) : new Float32Array(n);
}

const lift = (x: Tensor | number, like: Tensor): Tensor =>
  typeof x === "number" ? new Tensor(like.dtype === "f64" ? Float64Array.of(x) : Float32Array.of(x), []) : x;

// One complete loop per operation and per operand pattern. A shared loop that took the operation
// as a function would be shorter, but the engine could not inline it, and it runs several times
// slower.
interface BinaryKernel {
  both(a: Data, b: Data, out: Data): void;
  /** b is a single number. */
  right(a: Data, b: number, out: Data): void;
}

const addKernel: BinaryKernel = {
  both(a, b, out) {
    for (let i = 0; i < out.length; i++) out[i] = a[i]! + b[i]!;
  },
  right(a, b, out) {
    for (let i = 0; i < out.length; i++) out[i] = a[i]! + b;
  },
};
const mulKernel: BinaryKernel = {
  both(a, b, out) {
    for (let i = 0; i < out.length; i++) out[i] = a[i]! * b[i]!;
  },
  right(a, b, out) {
    for (let i = 0; i < out.length; i++) out[i] = a[i]! * b;
  },
};
const subKernel: BinaryKernel = {
  both(a, b, out) {
    for (let i = 0; i < out.length; i++) out[i] = a[i]! - b[i]!;
  },
  right(a, b, out) {
    for (let i = 0; i < out.length; i++) out[i] = a[i]! - b;
  },
};
const divKernel: BinaryKernel = {
  both(a, b, out) {
    for (let i = 0; i < out.length; i++) out[i] = a[i]! / b[i]!;
  },
  right(a, b, out) {
    for (let i = 0; i < out.length; i++) out[i] = a[i]! / b;
  },
};

function binary(kernel: BinaryKernel, a: Tensor, b: Tensor): { data: Data; shape: readonly number[] } {
  if (sameShape(a.shape, b.shape)) {
    const data = allocate(a.size, a, b);
    kernel.both(a.data, b.data, data);
    return { data, shape: a.shape };
  }
  const shape = broadcastShape(a.shape, b.shape);
  const data = allocate(sizeOf(shape), a, b);
  if (b.size === 1 && a.size === data.length) {
    kernel.right(a.data, b.data[0]!, data);
  } else {
    // Stretching first costs one copy and keeps the kernels to two simple loops.
    kernel.both(stretch(a, shape), stretch(b, shape), data);
  }
  return { data, shape };
}

const stretch = (t: Tensor, shape: readonly number[]): Data =>
  sameShape(t.shape, shape) ? t.data : broadcastTo(t.detach(), shape).data;

export function add(a: Tensor, other: Tensor | number): Tensor {
  const b = lift(other, a);
  const { data, shape } = binary(addKernel, a, b);
  return record("add", data, shape, [a, b], [(g) => sumTo(g, a.shape), (g) => sumTo(g, b.shape)]);
}

export function sub(a: Tensor, other: Tensor | number): Tensor {
  const b = lift(other, a);
  const { data, shape } = binary(subKernel, a, b);
  return record("sub", data, shape, [a, b], [(g) => sumTo(g, a.shape), (g) => sumTo(neg(g), b.shape)]);
}

export function mul(a: Tensor, other: Tensor | number): Tensor {
  const b = lift(other, a);
  const { data, shape } = binary(mulKernel, a, b);
  return record("mul", data, shape, [a, b], [
    (g) => sumTo(mul(g, b), a.shape),
    (g) => sumTo(mul(g, a), b.shape),
  ]);
}

export function div(a: Tensor, other: Tensor | number): Tensor {
  const b = lift(other, a);
  const { data, shape } = binary(divKernel, a, b);
  return record("div", data, shape, [a, b], [
    (g) => sumTo(div(g, b), a.shape),
    (g) => sumTo(neg(div(mul(g, a), mul(b, b))), b.shape),
  ]);
}

function unary(
  name: string,
  a: Tensor,
  kernel: (x: Data, y: Data) => void,
  vjp: (g: Tensor, y: () => Tensor) => Tensor,
): Tensor {
  const data = allocate(a.size, a);
  kernel(a.data, data);
  // The rule for exp or tanh is shortest in terms of the result, so it gets that too.
  const out: Tensor = record(name, data, a.shape, [a], [(g) => vjp(g, () => out)]);
  return out;
}

export const neg = (a: Tensor): Tensor =>
  unary("neg", a, (x, y) => {
    for (let i = 0; i < y.length; i++) y[i] = -x[i]!;
  }, (g) => neg(g));

export const exp = (a: Tensor): Tensor =>
  unary("exp", a, (x, y) => {
    for (let i = 0; i < y.length; i++) y[i] = Math.exp(x[i]!);
  }, (g, y) => mul(g, y()));

export const log = (a: Tensor): Tensor =>
  unary("log", a, (x, y) => {
    for (let i = 0; i < y.length; i++) y[i] = Math.log(x[i]!);
  }, (g) => div(g, a));

export const sin = (a: Tensor): Tensor =>
  unary("sin", a, (x, y) => {
    for (let i = 0; i < y.length; i++) y[i] = Math.sin(x[i]!);
  }, (g) => mul(g, cos(a)));

export const cos = (a: Tensor): Tensor =>
  unary("cos", a, (x, y) => {
    for (let i = 0; i < y.length; i++) y[i] = Math.cos(x[i]!);
  }, (g) => neg(mul(g, sin(a))));

export const tanh = (a: Tensor): Tensor =>
  unary("tanh", a, (x, y) => {
    for (let i = 0; i < y.length; i++) y[i] = Math.tanh(x[i]!);
  }, (g, y) => mul(g, sub(y().like(1), mul(y(), y()))));

export const sigmoid = (a: Tensor): Tensor =>
  unary("sigmoid", a, (x, y) => {
    for (let i = 0; i < y.length; i++) y[i] = 1 / (1 + Math.exp(-x[i]!));
  }, (g, y) => mul(g, mul(y(), sub(y().like(1), y()))));

/** log(1 + e^x), a smooth relu, arranged so that large inputs do not overflow. */
export const softplus = (a: Tensor): Tensor =>
  unary("softplus", a, (x, y) => {
    for (let i = 0; i < y.length; i++) y[i] = Math.max(x[i]!, 0) + Math.log1p(Math.exp(-Math.abs(x[i]!)));
  }, (g) => mul(g, sigmoid(a)));

export const relu = (a: Tensor): Tensor =>
  unary("relu", a, (x, y) => {
    for (let i = 0; i < y.length; i++) y[i] = x[i]! > 0 ? x[i]! : 0;
  }, (g) => mul(g, step(a)));

/** 1 where positive, else 0. Flat everywhere, so it passes no gradient on. */
function step(a: Tensor): Tensor {
  const out = allocate(a.size, a);
  const x = a.data;
  for (let i = 0; i < out.length; i++) out[i] = x[i]! > 0 ? 1 : 0;
  return new Tensor(out, a.shape);
}

/** Raises to a constant power. */
export function pow(a: Tensor, p: number): Tensor {
  return unary("pow", a, (x, y) => {
    if (p === 0.5) for (let i = 0; i < y.length; i++) y[i] = Math.sqrt(x[i]!);
    else if (p === -0.5) for (let i = 0; i < y.length; i++) y[i] = 1 / Math.sqrt(x[i]!);
    else for (let i = 0; i < y.length; i++) y[i] = x[i]! ** p;
  }, (g) => (p === 0 ? a.like(0) : p === 1 ? g : mul(g, mul(pow(a, p - 1), p))));
}

/** The smooth cousin of relu that transformers use, in the tanh form GPT-2 made common. */
export function gelu(a: Tensor): Tensor {
  return unary("gelu", a, (x, y) => {
    if (mapWithWasm(x, y, (k, from, to) => k.gelu(x.length, from, to))) return;
    for (let i = 0; i < y.length; i++) {
      const v = x[i]!;
      y[i] = 0.5 * v * (1 + Math.tanh(GELU_A * (v + GELU_B * v * v * v)));
    }
  }, (g) => mul(g, geluSlope(a)));
}
const GELU_A = Math.sqrt(2 / Math.PI);
const GELU_B = 0.044715;

function geluSlope(a: Tensor): Tensor {
  return unary("gelu'", a, (x, y) => {
    if (mapWithWasm(x, y, (k, from, to) => k.gelu_slope(x.length, from, to))) return;
    for (let i = 0; i < y.length; i++) {
      const v = x[i]!;
      const t = Math.tanh(GELU_A * (v + GELU_B * v * v * v));
      y[i] = 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * GELU_A * (1 + 3 * GELU_B * v * v);
    }
  }, (g) => {
    // Rarely needed (second derivatives only), so it is spelled out with ordinary operations.
    const inner = add(mul(a, GELU_A), mul(pow(a, 3), GELU_A * GELU_B));
    const slope = add(mul(mul(a, a), 3 * GELU_A * GELU_B), GELU_A);
    const t = tanh(inner);
    const sech2 = sub(t.like(1), mul(t, t));
    const bend = sub(mul(mul(a, a), 3 * GELU_A * GELU_B), mul(mul(a, t), mul(slope, slope)));
    return mul(g, mul(sech2, add(slope, bend)));
  });
}

export function assertShape(t: Tensor, ok: boolean, wanted: string): void {
  if (!ok) throw new RangeError(`Expected ${wanted}, but the shape is ${show(t.shape)}.`);
}
