import { KERNELS_BASE64 } from "./kernels.generated.ts";

/** What packages/kernels exports. Pointers are byte addresses in `memory`. */
export interface Kernels {
  memory: WebAssembly.Memory;
  __heap_base: WebAssembly.Global;
  scratch_len(k: number, m: number): number;
  gemm(
    batch: number, n: number, k: number, m: number,
    a: number, transA: number, b: number, transB: number, c: number, scratch: number,
  ): void;
  softmax(rows: number, width: number, x: number, y: number): void;
  gelu(length: number, x: number, y: number): void;
  gelu_slope(length: number, x: number, y: number): void;
}

const PAGE = 65536;
let kernels: Kernels | null | undefined;
let enabled = true;

/** The compiled kernels, or null where WebAssembly SIMD is missing, blocked or turned off. */
export function wasm(): Kernels | null {
  if (!enabled) return null;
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

/** Turns the WebAssembly kernels off or on, for tests and benchmarks. */
export function useWasm(on: boolean): void {
  enabled = on;
}

/** Which implementation does the heavy work right now. */
export function backend(): "wasm-simd" | "javascript" {
  return wasm() ? "wasm-simd" : "javascript";
}

/**
 * Room for `length` floats in the kernels' memory. Every call reuses the same room: inputs are
 * copied in and the result copied out, so nothing in there has to be tracked or freed.
 */
export function arena(k: Kernels, length: number): { floats: Float32Array; at(index: number): number } {
  const base = (k.__heap_base.value + 15) & ~15;
  const missing = base + 4 * length - k.memory.buffer.byteLength;
  if (missing > 0) k.memory.grow(Math.ceil(missing / PAGE));
  return { floats: new Float32Array(k.memory.buffer, base, length), at: (index) => base + 4 * index };
}

/** Runs a kernel that maps an array to another of the same length. False if none could run. */
export function mapWithWasm(
  x: Float32Array | Float64Array,
  y: Float32Array | Float64Array,
  run: (k: Kernels, x: number, y: number) => void,
): boolean {
  const k = x.length >= 64 && x instanceof Float32Array ? wasm() : null;
  if (!k) return false;
  const heap = arena(k, 2 * x.length);
  heap.floats.set(x);
  run(k, heap.at(0), heap.at(x.length));
  y.set(heap.floats.subarray(x.length));
  return true;
}
