import { KERNELS_BASE64 } from "./kernels.generated.ts";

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

interface Kernels {
  memory: WebAssembly.Memory;
  __heap_base: WebAssembly.Global;
  scratch_len(k: number, m: number): number;
  gemm(
    batch: number, n: number, k: number, m: number,
    a: number, transA: number, b: number, transB: number, c: number, scratch: number,
  ): void;
}

const PAGE = 65536;
let kernels: Kernels | null | undefined;
let enabled = true;

/** Compiled on first use. Stays null where WebAssembly SIMD is missing or blocked. */
function load(): Kernels | null {
  if (kernels !== undefined) return kernels;
  try {
    const bytes = Uint8Array.from(atob(KERNELS_BASE64), (ch) => ch.charCodeAt(0));
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes));
    kernels = instance.exports as unknown as Kernels;
  } catch {
    kernels = null;
  }
  return kernels;
}

/** Which implementation multiplies large matrices right now. */
export function matmulBackend(): "wasm-simd" | "javascript" {
  return enabled && load() ? "wasm-simd" : "javascript";
}

/** Turns the WebAssembly kernel off or on, for tests and benchmarks. */
export function useWasm(on: boolean): void {
  enabled = on;
}

/** Below this many multiplications the copy into WebAssembly memory costs more than it saves. */
const WORTH_COPYING = 2048;

/** Multiplies with the fastest implementation available. `c` must arrive filled with zeros. */
export function matmulInto(a: NumericArray, b: NumericArray, c: NumericArray, spec: MatmulSpec): void {
  const { batch, n, k, m } = spec;
  const single = a instanceof Float32Array && b instanceof Float32Array && c instanceof Float32Array;
  const wasm = single && enabled && batch * n * k * m >= WORTH_COPYING ? load() : null;
  if (!wasm) return matmulPlain(a, b, c, spec);

  const base = (wasm.__heap_base.value + 15) & ~15;
  const at = { a: 0, b: a.length, c: a.length + b.length, scratch: a.length + b.length + c.length };
  const bytes = base + 4 * (at.scratch + wasm.scratch_len(k, m));
  const missing = bytes - wasm.memory.buffer.byteLength;
  if (missing > 0) wasm.memory.grow(Math.ceil(missing / PAGE));

  const heap = new Float32Array(wasm.memory.buffer, base);
  heap.set(a as Float32Array, at.a);
  heap.set(b as Float32Array, at.b);
  wasm.gemm(
    batch, n, k, m,
    base + 4 * at.a, +spec.transA, base + 4 * at.b, +spec.transB, base + 4 * at.c, base + 4 * at.scratch,
  );
  (c as Float32Array).set(heap.subarray(at.c, at.c + c.length));
}
