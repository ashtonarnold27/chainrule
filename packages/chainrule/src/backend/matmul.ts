import { arena, wasm } from "./wasm.ts";

/** One product, or a stack of them: `C[i] = op(A[i]) * op(B[i])`, where op may transpose. */
export interface MatmulSpec {
  batch: number;
  /** Rows of op(A) and of C. */
  n: number;
  /** Columns of op(A), which are the rows of op(B). */
  k: number;
  /** Columns of op(B) and of C. */
  m: number;
  transA: boolean;
  transB: boolean;
}

export type NumericArray = Float32Array | Float64Array;

/** The reference version: plain loops, any precision. The fast kernel is tested against it. */
export function matmulPlain(
  a: NumericArray,
  b: NumericArray,
  c: NumericArray,
  { batch, n, k, m, transA, transB }: MatmulSpec,
): void {
  const aDown = transA ? 1 : k;
  const aAlong = transA ? n : 1;
  const bDown = transB ? 1 : m;
  const bAlong = transB ? k : 1;
  for (let s = 0; s < batch; s++) {
    const a0 = s * n * k;
    const b0 = s * k * m;
    const c0 = s * n * m;
    for (let i = 0; i < n; i++) {
      const row = c0 + i * m;
      for (let p = 0; p < k; p++) {
        const x = a[a0 + i * aDown + p * aAlong]!;
        let from = b0 + p * bDown;
        for (let j = 0; j < m; j++, from += bAlong) c[row + j]! += x * b[from]!;
      }
    }
  }
}

/** Below this many multiplications the copy into WebAssembly memory costs more than it saves. */
const WORTH_COPYING = 2048;

/** Multiplies with the fastest implementation available. `c` must arrive filled with zeros. */
export function matmulInto(a: NumericArray, b: NumericArray, c: NumericArray, spec: MatmulSpec): void {
  const { batch, n, k, m, transA, transB } = spec;
  const single = a instanceof Float32Array && b instanceof Float32Array && c instanceof Float32Array;
  const kernels = single && batch * n * k * m >= WORTH_COPYING ? wasm() : null;
  if (!kernels) return matmulPlain(a, b, c, spec);

  const inputs = a.length + b.length;
  const heap = arena(kernels, inputs + c.length + kernels.scratch_len(k, m));
  heap.floats.set(a, 0);
  heap.floats.set(b, a.length);
  kernels.gemm(
    batch, n, k, m,
    heap.at(0), +transA, heap.at(a.length), +transB, heap.at(inputs), heap.at(inputs + c.length),
  );
  c.set(heap.floats.subarray(inputs, inputs + c.length));
}
