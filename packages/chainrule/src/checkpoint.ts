import { sizeOf } from "./shape.ts";

export interface StoredTensor {
  shape: readonly number[];
  data: Float32Array | Int8Array;
}
/** Named tensors, as `Module.state()` gives them. */
export type Stored = Record<string, StoredTensor>;

/**
 * Writes tensors in the safetensors format, which PyTorch and most other libraries can read: the
 * length of a header, the header as JSON, then the numbers of one tensor after another.
 */
export function toSafetensors(tensors: Stored, notes: Record<string, string> = {}): Uint8Array<ArrayBuffer> {
  const header: Record<string, unknown> = { __metadata__: notes };
  // Four-byte numbers first, so that each starts at a multiple of four.
  const entries = Object.entries(tensors).toSorted(([, a], [, b]) => b.data.BYTES_PER_ELEMENT - a.data.BYTES_PER_ELEMENT);
  let end = 0;
  for (const [name, { shape, data }] of entries) {
    if (sizeOf(shape) !== data.length) throw new RangeError(`"${name}" has ${data.length} numbers, not [${shape.join(", ")}].`);
    const start = end;
    end += data.byteLength;
    header[name] = { dtype: data instanceof Int8Array ? "I8" : "F32", shape, data_offsets: [start, end] };
  }
  const text = JSON.stringify(header);
  // Spaces after the JSON bring the numbers to a multiple of eight.
  const json = new TextEncoder().encode(text);
  const length = Math.ceil(json.length / 8) * 8;
  const file = new Uint8Array(8 + length + end);
  new DataView(file.buffer).setBigUint64(0, BigInt(length), true);
  file.fill(32, 8, 8 + length);
  file.set(json, 8);
  let at = 8 + length;
  for (const [, { data }] of entries) {
    file.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), at);
    at += data.byteLength;
  }
  return file;
}

/** Reads what `toSafetensors` or another library wrote, as long as it holds only 32-bit floats and 8-bit integers. */
export function fromSafetensors(file: Uint8Array): { tensors: Stored; notes: Record<string, string> } {
  const broken = (why: string): Error => new Error(`This is not a safetensors file: ${why}.`);
  if (file.length < 8) throw broken("it is too short");
  const length = Number(new DataView(file.buffer, file.byteOffset).getBigUint64(0, true));
  if (length > file.length - 8) throw broken("its header is cut off");
  let header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>;
  try {
    header = JSON.parse(new TextDecoder().decode(file.subarray(8, 8 + length)));
  } catch {
    throw broken("its header is not JSON");
  }
  const { __metadata__: notes = {}, ...entries } = header;
  const tensors: Stored = {};
  for (const [name, { dtype, shape, data_offsets: [start, end] }] of Object.entries(entries)) {
    const Kind = dtype === "F32" ? Float32Array : dtype === "I8" ? Int8Array : null;
    if (!Kind) throw new Error(`"${name}" holds ${dtype} numbers, which cannot be read here.`);
    if (start < 0 || 8 + length + end > file.length || sizeOf(shape) * Kind.BYTES_PER_ELEMENT !== end - start) {
      throw broken(`"${name}" does not fit its shape`);
    }
    // A copy, because the numbers may not lie at a multiple of four.
    tensors[name] = { shape, data: new Kind(file.slice(8 + length + start, 8 + length + end).buffer) };
  }
  return { tensors, notes: notes as unknown as Record<string, string> };
}

const SCALE = ".scale";

/**
 * Rounds every matrix to 8-bit integers, a quarter of the size. Each row has a scale of its own, so
 * one large weight costs only its own row precision. Vectors, such as biases, are few and stay exact.
 */
export function quantize(tensors: Stored): Stored {
  const out: Stored = {};
  for (const [name, tensor] of Object.entries(tensors)) {
    if (tensor.shape.length < 2) {
      out[name] = tensor;
      continue;
    }
    const width = tensor.shape.at(-1)!;
    const rows = tensor.data.length / width;
    const small = new Int8Array(tensor.data.length);
    const scales = new Float32Array(rows);
    for (let r = 0; r < rows; r++) {
      const row = tensor.data.subarray(r * width, (r + 1) * width);
      let top = 0;
      for (const v of row) top = Math.max(top, Math.abs(v));
      scales[r] = top / 127;
      for (let i = 0; i < width; i++) small[r * width + i] = top === 0 ? 0 : Math.round((row[i]! / top) * 127);
    }
    out[name] = { shape: tensor.shape, data: small };
    out[name + SCALE] = { shape: [rows], data: scales };
  }
  return out;
}

/** Turns the result of `quantize` back into 32-bit floats. */
export function dequantize(tensors: Stored): Record<string, { shape: number[]; data: Float32Array }> {
  const out: Record<string, { shape: number[]; data: Float32Array }> = {};
  for (const [name, { shape, data }] of Object.entries(tensors)) {
    if (data instanceof Float32Array) {
      if (!(name.endsWith(SCALE) && tensors[name.slice(0, -SCALE.length)]?.data instanceof Int8Array)) {
        out[name] = { shape: [...shape], data };
      }
      continue;
    }
    const scales = tensors[name + SCALE];
    if (!scales) throw new Error(`"${name}" was rounded, but its scales are missing.`);
    const width = shape.at(-1)!;
    out[name] = { shape: [...shape], data: Float32Array.from(data, (v, i) => v * scales.data[Math.floor(i / width)]!) };
  }
  return out;
}
