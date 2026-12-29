import { record } from "../autograd.ts";
import {
  broadcastStrides, forEachRow, normalizeAxis, sameShape, show, sizeOf, stridesOf, type Shape,
} from "../shape.ts";
import type { Tensor } from "../tensor.ts";
import { allocate, mul } from "./arithmetic.ts";

// Operations that move numbers without changing them come in pairs, each being the other's
// derivative: broadcast and sum, slice and pad, take and put. Mathematically they are linear maps
// and their transposes.

export function reshape(a: Tensor, shape: readonly number[]): Tensor {
  const known = shape.reduce((n, d) => (d === -1 ? n : n * d), 1);
  const full = shape.map((d) => (d === -1 ? a.size / known : d));
  if (sizeOf(full) !== a.size || full.some((d) => !Number.isInteger(d))) {
    throw new RangeError(`A tensor of shape ${show(a.shape)} cannot be reshaped to ${show(shape)}.`);
  }
  return record("reshape", a.data, full, [a], [(g) => reshape(g, a.shape)]);
}

export function permute(a: Tensor, order: readonly number[]): Tensor {
  if (order.length !== a.rank || new Set(order).size !== a.rank) {
    throw new RangeError(`[${order.join(", ")}] is not an ordering of ${a.rank} axes.`);
  }
  const shape = order.map((axis) => a.shape[axis]!);
  const from = stridesOf(a.shape);
  const strides = order.map((axis) => from[axis]!);
  const out = allocate(a.size, a);
  const x = a.data;
  const length = shape.at(-1) ?? 1;
  const step = strides.at(-1) ?? 1;
  forEachRow(shape, strides, (row, offset) => {
    const start = row * length;
    for (let i = 0, at = offset; i < length; i++, at += step) out[start + i] = x[at]!;
  });
  const inverse = order.map((_, i) => order.indexOf(i));
  return record("permute", out, shape, [a], [(g) => permute(g, inverse)]);
}

export function broadcastTo(a: Tensor, shape: Shape): Tensor {
  if (sameShape(a.shape, shape)) return a;
  const strides = broadcastStrides(a.shape, shape);
  const out = allocate(sizeOf(shape), a);
  const x = a.data;
  const length = shape.at(-1) ?? 1;
  const step = strides.at(-1) ?? 0;
  forEachRow(shape, strides, (row, offset) => {
    const start = row * length;
    if (step === 0) out.fill(x[offset]!, start, start + length);
    else for (let i = 0; i < length; i++) out[start + i] = x[offset + i]!;
  });
  return record("broadcast", out, shape, [a], [(g) => sumTo(g, a.shape)]);
}

/** Undoes a broadcast by adding up every copy. */
export function sumTo(a: Tensor, shape: Shape): Tensor {
  if (sameShape(a.shape, shape)) return a;
  const strides = broadcastStrides(shape, a.shape);
  const out = allocate(sizeOf(shape), a);
  const x = a.data;
  const length = a.shape.at(-1) ?? 1;
  const step = strides.at(-1) ?? 0;
  forEachRow(a.shape, strides, (row, offset) => {
    const start = row * length;
    if (step === 0) {
      let total = 0;
      for (let i = 0; i < length; i++) total += x[start + i]!;
      out[offset]! += total;
    } else {
      for (let i = 0; i < length; i++) out[offset + i]! += x[start + i]!;
    }
  });
  return record("sum", out, shape, [a], [(g) => broadcastTo(g, a.shape)]);
}

export function sum(a: Tensor, axes?: number | readonly number[], keepDims = false): Tensor {
  const list = axes === undefined ? a.shape.map((_, i) => i) : typeof axes === "number" ? [axes] : axes;
  const gone = new Set(list.map((axis) => normalizeAxis(axis, a.rank)));
  const kept = a.shape.map((d, i) => (gone.has(i) ? 1 : d));
  const total = sumTo(a, kept);
  return keepDims ? total : reshape(total, a.shape.filter((_, i) => !gone.has(i)));
}

export function mean(a: Tensor, axes?: number | readonly number[], keepDims = false): Tensor {
  const total = sum(a, axes, keepDims);
  return mul(total, total.size / a.size);
}

export function slice(a: Tensor, axis: number, start: number, end: number): Tensor {
  const at = normalizeAxis(axis, a.rank);
  const length = a.shape[at]!;
  if (!(start >= 0 && start < end && end <= length)) {
    throw new RangeError(`${start} to ${end} is not a range inside an axis of length ${length}.`);
  }
  const shape = a.shape.with(at, end - start);
  const inner = sizeOf(a.shape.slice(at + 1));
  const outer = sizeOf(a.shape.slice(0, at));
  const out = allocate(sizeOf(shape), a);
  const run = (end - start) * inner;
  for (let i = 0; i < outer; i++) {
    const from = (i * length + start) * inner;
    out.set(a.data.subarray(from, from + run), i * run);
  }
  return record("slice", out, shape, [a], [(g) => pad(g, at, start, length)]);
}

/** Places `a` at `start` inside an axis of `length` zeros. */
export function pad(a: Tensor, axis: number, start: number, length: number): Tensor {
  const own = a.shape[axis]!;
  const shape = a.shape.with(axis, length);
  const inner = sizeOf(a.shape.slice(axis + 1));
  const outer = sizeOf(a.shape.slice(0, axis));
  const out = allocate(sizeOf(shape), a);
  const run = own * inner;
  for (let i = 0; i < outer; i++) {
    out.set(a.data.subarray(i * run, (i + 1) * run), (i * length + start) * inner);
  }
  return record("pad", out, shape, [a], [(g) => slice(g, axis, start, start + own)]);
}

export function concat(parts: readonly Tensor[], axis: number): Tensor {
  const first = parts[0];
  if (!first) throw new RangeError("There is nothing to concatenate.");
  const at = normalizeAxis(axis, first.rank);
  for (const p of parts) {
    if (p.rank !== first.rank || p.shape.some((d, i) => i !== at && d !== first.shape[i])) {
      throw new RangeError(`Shapes ${show(first.shape)} and ${show(p.shape)} do not fit end to end.`);
    }
  }
  const length = parts.reduce((n, p) => n + p.shape[at]!, 0);
  const shape = first.shape.with(at, length);
  const inner = sizeOf(first.shape.slice(at + 1));
  const outer = sizeOf(first.shape.slice(0, at));
  const out = allocate(sizeOf(shape), ...parts);
  const starts: number[] = [];
  let start = 0;
  for (const p of parts) {
    const run = p.shape[at]! * inner;
    for (let i = 0; i < outer; i++) {
      out.set(p.data.subarray(i * run, (i + 1) * run), (i * length + start) * inner);
    }
    starts.push(start);
    start += p.shape[at]!;
  }
  return record("concat", out, shape, parts, parts.map((p, i) => (g: Tensor) =>
    slice(g, at, starts[i]!, starts[i]! + p.shape[at]!)));
}

/** Picks values by their position in the flattened tensor. */
export function take(a: Tensor, indices: Int32Array, shape: Shape): Tensor {
  const out = allocate(indices.length, a);
  const x = a.data;
  for (let i = 0; i < out.length; i++) out[i] = x[indices[i]!]!;
  return record("take", out, shape, [a], [(g) => put(g, indices, a.shape)]);
}

/** Adds each value of `a` into its position in a tensor of zeros. */
export function put(a: Tensor, indices: Int32Array, shape: Shape): Tensor {
  const out = allocate(sizeOf(shape), a);
  const x = a.data;
  for (let i = 0; i < x.length; i++) out[indices[i]!]! += x[i]!;
  return record("put", out, shape, [a], [(g) => take(g, indices, a.shape)]);
}

/** Looks up whole rows of a matrix: what an embedding layer does. */
export function takeRows(a: Tensor, rows: Int32Array, leading: Shape): Tensor {
  const width = a.shape[1]!;
  const count = a.shape[0]!;
  const out = allocate(rows.length * width, a);
  for (let i = 0; i < rows.length; i++) {
    const from = rows[i]!;
    if (from < 0 || from >= count) throw new RangeError(`There is no row ${from} in a table of ${count}.`);
    out.set(a.data.subarray(from * width, (from + 1) * width), i * width);
  }
  return record("takeRows", out, [...leading, width], [a], [(g) => putRows(g, rows, a.shape)]);
}

function putRows(a: Tensor, rows: Int32Array, shape: Shape): Tensor {
  const width = shape[1]!;
  const out = allocate(sizeOf(shape), a);
  const x = a.data;
  for (let i = 0; i < rows.length; i++) {
    const to = rows[i]! * width;
    for (let j = 0; j < width; j++) out[to + j]! += x[i * width + j]!;
  }
  return record("putRows", out, shape, [a], [(g) => takeRows(g, rows, a.shape.slice(0, -1))]);
}

/** The largest value along an axis. The gradient goes to the winner alone. */
export function max(a: Tensor, axis = -1, keepDims = false): Tensor {
  const at = normalizeAxis(axis, a.rank);
  const length = a.shape[at]!;
  const inner = sizeOf(a.shape.slice(at + 1));
  const outer = sizeOf(a.shape.slice(0, at));
  const winners = new Int32Array(outer * inner);
  for (let i = 0; i < outer; i++) {
    for (let j = 0; j < inner; j++) {
      let best = i * length * inner + j;
      for (let k = 1; k < length; k++) {
        const candidate = (i * length + k) * inner + j;
        if (a.data[candidate]! > a.data[best]!) best = candidate;
      }
      winners[i * inner + j] = best;
    }
  }
  return take(a, winners, keepDims ? a.shape.with(at, 1) : a.shape.toSpliced(at, 1));
}

/** The position of the largest value in each row of the last axis. */
export function argmax(a: Tensor): Int32Array {
  const width = a.shape.at(-1) ?? 1;
  const out = new Int32Array(a.size / width);
  for (let row = 0; row < out.length; row++) {
    let best = 0;
    for (let j = 1; j < width; j++) {
      if (a.data[row * width + j]! > a.data[row * width + best]!) best = j;
    }
    out[row] = best;
  }
  return out;
}
