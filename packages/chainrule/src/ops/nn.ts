import { record } from "../autograd.ts";
import { mapWithWasm } from "../backend/wasm.ts";
import { sizeOf, type Shape } from "../shape.ts";
import { Tensor } from "../tensor.ts";
import { allocate, assertShape, exp, mul, neg, softplus, sub } from "./arithmetic.ts";
import { matmul } from "./linalg.ts";
import { mean, reshape, sum, take } from "./movement.ts";

/** Turns the last axis into probabilities. */
export function softmax(a: Tensor): Tensor {
  const width = a.shape.at(-1) ?? 1;
  const out = allocate(a.size, a);
  const x = a.data;
  const done = mapWithWasm(x, out, (k, from, to) => k.softmax(x.length / width, width, from, to));
  for (let start = done ? x.length : 0; start < x.length; start += width) {
    const end = start + width;
    let top = -Infinity;
    for (let i = start; i < end; i++) if (x[i]! > top) top = x[i]!;
    let total = 0;
    // Shifting by the largest value changes nothing mathematically and keeps exp from overflowing.
    for (let i = start; i < end; i++) total += out[i] = Math.exp(x[i]! - top);
    for (let i = start; i < end; i++) out[i]! /= total;
  }
  const y: Tensor = record("softmax", out, a.shape, [a], [
    (g) => {
      const gy = mul(g, y);
      return sub(gy, mul(y, sum(gy, -1, true)));
    },
  ]);
  return y;
}

/** log(softmax(a)), computed directly so that tiny probabilities do not become log(0). */
export function logSoftmax(a: Tensor): Tensor {
  const width = a.shape.at(-1) ?? 1;
  const out = allocate(a.size, a);
  const x = a.data;
  for (let start = 0; start < x.length; start += width) {
    const end = start + width;
    let top = -Infinity;
    for (let i = start; i < end; i++) if (x[i]! > top) top = x[i]!;
    let total = 0;
    for (let i = start; i < end; i++) total += Math.exp(x[i]! - top);
    const shift = top + Math.log(total);
    for (let i = start; i < end; i++) out[i] = x[i]! - shift;
  }
  const y: Tensor = record("logSoftmax", out, a.shape, [a], [
    (g) => sub(g, mul(exp(y), sum(g, -1, true))),
  ]);
  return y;
}

/** The average surprise at the right answers. `labels` holds one class per row of the last axis. */
export function crossEntropy(logits: Tensor, labels: ArrayLike<number>): Tensor {
  const width = logits.shape.at(-1) ?? 1;
  const rows = logits.size / width;
  if (labels.length !== rows) throw new RangeError(`${labels.length} labels for ${rows} predictions.`);
  const picked = new Int32Array(rows);
  for (let i = 0; i < rows; i++) {
    const label = labels[i]!;
    if (!(label >= 0 && label < width)) throw new RangeError(`Label ${label} is not one of ${width} classes.`);
    picked[i] = i * width + label;
  }
  return neg(mean(take(logSoftmax(logits), picked, [rows])));
}

/** Cross-entropy for a yes-or-no question. `targets` holds a 1 or 0 for each logit. */
export function binaryCrossEntropy(logits: Tensor, targets: Tensor): Tensor {
  return mean(sub(softplus(logits), mul(logits, targets)));
}

export function mse(prediction: Tensor, target: Tensor): Tensor {
  const error = sub(prediction, target);
  return mean(mul(error, error));
}

interface Window {
  kernel: number;
  stride: number;
  pad: number;
}

const slots = (length: number, { kernel, stride, pad }: Window): number =>
  Math.floor((length + 2 * pad - kernel) / stride) + 1;

/** Calls `copy` for every run of numbers that a window shares with the image. */
function eachWindowRow(
  image: Shape,
  w: Window,
  copy: (imageAt: number, windowAt: number, length: number) => void,
): void {
  const [n, height, width, channels] = image as [number, number, number, number];
  const rows = slots(height, w);
  const cols = slots(width, w);
  const patch = w.kernel * w.kernel * channels;
  for (let i = 0, to = 0; i < n; i++) {
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++, to += patch) {
        const left = c * w.stride - w.pad;
        const from = Math.max(left, 0);
        const until = Math.min(left + w.kernel, width);
        if (until <= from) continue;
        for (let k = 0; k < w.kernel; k++) {
          const y = r * w.stride - w.pad + k;
          if (y < 0 || y >= height) continue;
          copy(
            ((i * height + y) * width + from) * channels,
            to + (k * w.kernel + from - left) * channels,
            (until - from) * channels,
          );
        }
      }
    }
  }
}

/** Lays out every window of an image as a row of a matrix. */
function unfold(a: Tensor, w: Window): Tensor {
  const [n, height, width, channels] = a.shape as [number, number, number, number];
  const shape = [n * slots(height, w) * slots(width, w), w.kernel * w.kernel * channels];
  const out = allocate(sizeOf(shape), a);
  const x = a.data;
  eachWindowRow(a.shape, w, (from, to, length) => {
    for (let i = 0; i < length; i++) out[to + i] = x[from + i]!;
  });
  return record("unfold", out, shape, [a], [(g) => fold(g, w, a.shape)]);
}

/** The transpose of `unfold`: adds the windows back into an image where they came from. */
function fold(a: Tensor, w: Window, image: Shape): Tensor {
  const out = allocate(sizeOf(image), a);
  const x = a.data;
  eachWindowRow(image, w, (to, from, length) => {
    for (let i = 0; i < length; i++) out[to + i]! += x[from + i]!;
  });
  return record("fold", out, image, [a], [(g) => unfold(g, w)]);
}

/**
 * Slides `weight` [kernel, kernel, in, out] over images [n, height, width, in].
 *
 * Every window becomes a row, and one matrix product applies every filter to every window. The
 * fast matmul then does all the arithmetic. Channels come last so that a window's row is made of
 * unbroken runs of memory, and so that the product comes out in the right order.
 */
export function conv2d(x: Tensor, weight: Tensor, stride = 1, pad = 0): Tensor {
  assertShape(x, x.rank === 4, "images as [n, height, width, channels]");
  const [kernel, kernelW, inputs, outputs] = weight.shape as [number, number, number, number];
  assertShape(weight, kernel === kernelW && inputs === x.shape[3], `a square kernel over ${x.shape[3]} channels`);
  const w = { kernel, stride, pad };
  const windows = unfold(x, w);
  const out = matmul(windows, reshape(weight, [-1, outputs]));
  return reshape(out, [x.shape[0]!, slots(x.shape[1]!, w), slots(x.shape[2]!, w), outputs]);
}

/** Keeps the largest value of every `size` x `size` square. */
export function maxPool2d(a: Tensor, size: number): Tensor {
  assertShape(a, a.rank === 4, "images as [n, height, width, channels]");
  const [n, height, width, channels] = a.shape as [number, number, number, number];
  const rows = Math.floor(height / size);
  const cols = Math.floor(width / size);
  const winners = new Int32Array(n * rows * cols * channels);
  const x = a.data;
  let to = 0;
  for (let i = 0; i < n; i++) {
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const corner = ((i * height + r * size) * width + c * size) * channels;
        for (let ch = 0; ch < channels; ch++) {
          let best = corner + ch;
          for (let dy = 0; dy < size; dy++) {
            for (let dx = 0; dx < size; dx++) {
              const at = corner + (dy * width + dx) * channels + ch;
              if (x[at]! > x[best]!) best = at;
            }
          }
          winners[to++] = best;
        }
      }
    }
  }
  return take(a, winners, [n, rows, cols, channels]);
}

/** Hides the future: position i may only attend to positions up to i. */
export function causalMask(length: number): Tensor {
  const data = new Float32Array(length * length);
  for (let i = 0; i < length; i++) data.fill(-Infinity, i * length + i + 1, (i + 1) * length);
  return new Tensor(data, [length, length]);
}
