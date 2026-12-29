import * as fc from "fast-check";
import { afterEach, expect, test } from "vitest";
import { matmulInto, matmulPlain, type MatmulSpec } from "../src/backend/matmul.ts";
import { matmul, matmulBackend, Random, tensor, useWasm } from "../src/index.ts";
import { worstError } from "./check.ts";

afterEach(() => useWasm(true));

test("this machine runs the WebAssembly kernel", () => {
  expect(matmulBackend()).toBe("wasm-simd");
});

test("a product small enough to check by hand", () => {
  expect(matmul(tensor([[1, 2], [3, 4]]), tensor([[5, 6], [7, 8]])).toArray()).toEqual([[19, 22], [43, 50]]);
});

// Sizes cross every boundary in the kernel: tiles of 6 and 8, blocks of 96 and 256.
const size = fc.oneof(fc.integer({ min: 1, max: 20 }), fc.constantFrom(95, 96, 97, 255, 256, 257, 300));

test("the WebAssembly kernel agrees with plain loops for any shape", () => {
  fc.assert(
    fc.property(
      fc.record({
        batch: fc.integer({ min: 1, max: 3 }), n: size, k: size, m: size,
        transA: fc.boolean(), transB: fc.boolean(),
      }),
      fc.integer(),
      (spec: MatmulSpec, seed) => {
        const rng = new Random(seed);
        const { batch, n, k, m } = spec;
        // Sums of small whole numbers are exact in 32 bits, so the results must match to the bit.
        const whole = (length: number): Float32Array => Float32Array.from({ length }, () => rng.int(17) - 8);
        const a = whole(batch * n * k);
        const b = whole(batch * k * m);
        const fast = new Float32Array(batch * n * m);
        const slow = new Float32Array(batch * n * m);
        matmulInto(a, b, fast, spec);
        matmulPlain(a, b, slow, spec);
        expect(worstError(fast, slow)).toBe(0);
      },
    ),
    { numRuns: 150 },
  );
});

test("turning WebAssembly off changes the speed, not the answer", () => {
  const rng = new Random(1);
  const [a, b] = [rng.normalTensor([40, 50]), rng.normalTensor([50, 30])];
  const fast = matmul(a, b);
  useWasm(false);
  expect(matmulBackend()).toBe("javascript");
  expect(worstError(matmul(a, b).data, fast.data)).toBeLessThan(1e-5);
});
