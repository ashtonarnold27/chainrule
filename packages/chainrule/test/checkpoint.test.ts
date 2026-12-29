import { expect, test } from "vitest";
import { dequantize, fromSafetensors, Linear, quantize, Random, toSafetensors, type Stored } from "../src/index.ts";

const tensors: Stored = {
  weight: { shape: [2, 3], data: Float32Array.of(1, -2, 0.5, 100, 0, -50) },
  rounded: { shape: [3], data: Int8Array.of(-127, 0, 127) },
  bias: { shape: [2], data: Float32Array.of(0.1, -0.2) },
  scalar: { shape: [], data: Float32Array.of(7) },
};

test("tensors come back from a file as they were", () => {
  const { tensors: back, notes } = fromSafetensors(toSafetensors(tensors, { steps: "12", name: "é" }));
  expect(back).toEqual(tensors);
  expect(notes).toEqual({ steps: "12", name: "é" });
});

test("a file is read wherever it starts in memory", () => {
  const file = toSafetensors(tensors);
  const shifted = new Uint8Array(file.length + 3);
  shifted.set(file, 3);
  expect(fromSafetensors(shifted.subarray(3)).tensors).toEqual(tensors);
});

// Python reads the same file: see scripts/check-safetensors.py.
test("the numbers lie where the format says", () => {
  const file = toSafetensors({ a: { shape: [1, 2], data: Float32Array.of(1.5, -2) } });
  const view = new DataView(file.buffer);
  const length = Number(view.getBigUint64(0, true));
  expect(length % 8).toBe(0);
  expect(JSON.parse(new TextDecoder().decode(file.subarray(8, 8 + length))).a).toEqual({
    dtype: "F32", shape: [1, 2], data_offsets: [0, 8],
  });
  expect([view.getFloat32(8 + length, true), view.getFloat32(12 + length, true)]).toEqual([1.5, -2]);
});

test("damaged and foreign files are refused with a reason", () => {
  const file = toSafetensors(tensors);
  expect(() => fromSafetensors(new Uint8Array(3))).toThrow("too short");
  expect(() => fromSafetensors(file.subarray(0, 40))).toThrow("header is cut off");
  expect(() => fromSafetensors(file.subarray(0, -1))).toThrow("does not fit its shape");
  expect(() => fromSafetensors(new TextEncoder().encode("\x04\0\0\0\0\0\0\0oops"))).toThrow("not JSON");
  const text = new TextDecoder("latin1").decode(file).replace('"F32"', '"F16"');
  expect(() => fromSafetensors(Uint8Array.from(text, (c) => c.charCodeAt(0)))).toThrow("F16");
  expect(() => toSafetensors({ a: { shape: [3], data: new Float32Array(2) } })).toThrow("not [3]");
});

test("rounding is off by at most half a step in each row, and leaves vectors alone", () => {
  const state = new Linear(50, 20, new Random(3)).state();
  const back = dequantize(quantize(state as Stored));
  expect(Object.keys(back)).toEqual(Object.keys(state));
  for (const [name, { shape, data }] of Object.entries(state)) {
    const width = shape.length < 2 ? 0 : shape.at(-1)!;
    data.forEach((v, i) => {
      const row = width === 0 ? [] : [...data.subarray(i - (i % width), i - (i % width) + width)];
      const step = Math.max(0, ...row.map(Math.abs)) / 127;
      expect(Math.abs(back[name]!.data[i]! - v)).toBeLessThanOrEqual(step / 2 + 1e-7);
    });
  }
});

test("a row of zeros stays zero", () => {
  const zeros: Stored = { a: { shape: [2, 2], data: new Float32Array(4) } };
  expect(dequantize(quantize(zeros))).toEqual(zeros);
});
