import { record } from "../autograd.ts";
import { matmulInto } from "../backend/matmul.ts";
import { broadcastShape, show, sizeOf } from "../shape.ts";
import type { Tensor } from "../tensor.ts";
import { allocate } from "./arithmetic.ts";
import { broadcastTo, reshape } from "./movement.ts";

/**
 * Matrix product over the last two axes. Leading axes are a batch and broadcast.
 *
 * The transpose flags matter for speed: the gradient of a product is made of products with one
 * factor transposed, and the kernel reads either orientation equally fast, so training never
 * has to transpose a matrix in memory.
 */
export function matmul(a: Tensor, b: Tensor, transA = false, transB = false): Tensor {
  if (a.rank < 2 || b.rank < 2) {
    throw new RangeError(`matmul needs matrices, but got ${show(a.shape)} and ${show(b.shape)}.`);
  }
  if (a.rank > 2 && b.rank === 2 && !transA) {
    // Many matrices times one: stack their rows into a single tall matrix.
    const tall = matmul(reshape(a, [-1, a.shape.at(-1)!]), b, false, transB);
    return reshape(tall, [...a.shape.slice(0, -1), tall.shape[1]!]);
  }
  const batchA = a.shape.slice(0, -2);
  const batchB = b.shape.slice(0, -2);
  const batch = broadcastShape(batchA, batchB);
  const x = broadcastTo(a, [...batch, ...a.shape.slice(-2)]);
  const y = broadcastTo(b, [...batch, ...b.shape.slice(-2)]);

  const [n, k] = transA ? [a.shape.at(-1)!, a.shape.at(-2)!] : [a.shape.at(-2)!, a.shape.at(-1)!];
  const [k2, m] = transB ? [b.shape.at(-1)!, b.shape.at(-2)!] : [b.shape.at(-2)!, b.shape.at(-1)!];
  if (k !== k2) {
    throw new RangeError(`Cannot multiply ${show(a.shape)} by ${show(b.shape)}: ${k} is not ${k2}.`);
  }
  const count = sizeOf(batch);
  const out = allocate(count * n * m, a, b);
  matmulInto(x.data, y.data, out, { batch: count, n, k, m, transA, transB });
  return record("matmul", out, [...batch, n, m], [x, y], [
    (g) => (transA ? matmul(y, g, transB, true) : matmul(g, y, false, !transB)),
    (g) => (transB ? matmul(g, x, true, transA) : matmul(x, g, !transA, false)),
  ]);
}
