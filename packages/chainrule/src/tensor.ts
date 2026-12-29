import { backward, type GraphNode } from "./autograd.ts";
import * as ops from "./ops/index.ts";
import { show, sizeOf, type Shape } from "./shape.ts";

export type Data = Float32Array | Float64Array;
export type DType = "f32" | "f64";
export type Nested = number | readonly Nested[];

export interface TensorOptions {
  /** Training uses f32. f64 exists to check gradients precisely. */
  dtype?: DType;
  requiresGrad?: boolean;
}

/**
 * An n-dimensional array of numbers that remembers how it was made.
 *
 * Values always sit densely in row-major order. Libraries with strided views avoid copies when
 * slicing and transposing, but then every operation has to handle strides. Here only the
 * operations that move data do, and all the others are simple loops.
 */
export class Tensor {
  readonly data: Data;
  readonly shape: Shape;
  requiresGrad = false;
  /** Filled in by `backward`, on leaves only. */
  grad: Tensor | null = null;
  /** How this tensor was computed, or null for a leaf. */
  node: GraphNode | null = null;

  constructor(data: Data, shape: Shape) {
    if (sizeOf(shape) !== data.length) {
      throw new RangeError(`${data.length} values do not fill a tensor of shape ${show(shape)}.`);
    }
    this.data = data;
    this.shape = shape;
  }

  get size(): number {
    return this.data.length;
  }
  get rank(): number {
    return this.shape.length;
  }
  get dtype(): DType {
    return this.data instanceof Float64Array ? "f64" : "f32";
  }

  /** The value of a tensor that holds a single number. */
  item(): number {
    if (this.size !== 1) throw new Error(`A tensor of shape ${show(this.shape)} is not a single number.`);
    return this.data[0]!;
  }

  /** Nested arrays, for reading and for tests. */
  toArray(): Nested {
    const build = (axis: number, offset: number, size: number): Nested => {
      if (axis === this.rank) return this.data[offset]!;
      const step = size / this.shape[axis]!;
      return Array.from({ length: this.shape[axis]! }, (_, i) => build(axis + 1, offset + i * step, step));
    };
    return build(0, 0, this.size);
  }

  /** A constant with this tensor's shape and precision. */
  like(value: number): Tensor {
    const data = this.dtype === "f64" ? new Float64Array(this.size) : new Float32Array(this.size);
    return new Tensor(value === 0 ? data : data.fill(value), this.shape);
  }

  /** The same values, cut off from the graph. */
  detach(): Tensor {
    return new Tensor(this.data, this.shape);
  }

  /** Asks for gradients with respect to this leaf. */
  track(): this {
    if (this.node) throw new Error("Only a leaf can be tracked; this tensor is already part of a graph.");
    this.requiresGrad = true;
    return this;
  }

  backward(seed?: Tensor): void {
    backward(this, seed);
  }

  add(other: Tensor | number): Tensor {
    return ops.add(this, other);
  }
  sub(other: Tensor | number): Tensor {
    return ops.sub(this, other);
  }
  mul(other: Tensor | number): Tensor {
    return ops.mul(this, other);
  }
  div(other: Tensor | number): Tensor {
    return ops.div(this, other);
  }
  neg(): Tensor {
    return ops.neg(this);
  }
  pow(exponent: number): Tensor {
    return ops.pow(this, exponent);
  }
  square(): Tensor {
    return ops.mul(this, this);
  }
  sqrt(): Tensor {
    return ops.pow(this, 0.5);
  }
  exp(): Tensor {
    return ops.exp(this);
  }
  log(): Tensor {
    return ops.log(this);
  }
  sin(): Tensor {
    return ops.sin(this);
  }
  cos(): Tensor {
    return ops.cos(this);
  }
  tanh(): Tensor {
    return ops.tanh(this);
  }
  sigmoid(): Tensor {
    return ops.sigmoid(this);
  }
  relu(): Tensor {
    return ops.relu(this);
  }
  gelu(): Tensor {
    return ops.gelu(this);
  }
  sum(axes?: number | readonly number[], keepDims = false): Tensor {
    return ops.sum(this, axes, keepDims);
  }
  mean(axes?: number | readonly number[], keepDims = false): Tensor {
    return ops.mean(this, axes, keepDims);
  }
  max(axis = -1, keepDims = false): Tensor {
    return ops.max(this, axis, keepDims);
  }
  matmul(other: Tensor): Tensor {
    return ops.matmul(this, other);
  }
  softmax(): Tensor {
    return ops.softmax(this);
  }
  logSoftmax(): Tensor {
    return ops.logSoftmax(this);
  }
  /** One dimension may be -1, and is worked out from the rest. */
  reshape(...shape: number[]): Tensor {
    return ops.reshape(this, shape);
  }
  permute(...order: number[]): Tensor {
    return ops.permute(this, order);
  }
  /** Swaps the last two axes. */
  transpose(): Tensor {
    const order = this.shape.map((_, i) => i);
    return ops.permute(this, [...order.slice(0, -2), ...order.slice(-2).toReversed()]);
  }
  slice(axis: number, start: number, end: number): Tensor {
    return ops.slice(this, axis, start, end);
  }
}

/** Builds a tensor from nested arrays: `tensor([[1, 2], [3, 4]])`. */
export function tensor(values: Nested | Data, options: TensorOptions = {}): Tensor {
  let flat: ArrayLike<number>;
  const shape: number[] = [];
  if (values instanceof Float32Array || values instanceof Float64Array) {
    flat = values;
    shape.push(values.length);
  } else {
    for (let v: Nested = values; typeof v !== "number"; v = v[0]!) {
      shape.push(v.length);
      if (v.length === 0) break;
    }
    const collected: number[] = [];
    const collect = (v: Nested, axis: number): void => {
      if (typeof v === "number") {
        if (axis !== shape.length) throw new RangeError("Nested arrays must all have the same depth.");
        collected.push(v);
      } else {
        if (v.length !== shape[axis]) throw new RangeError("Nested arrays must all have the same length.");
        for (const child of v) collect(child, axis + 1);
      }
    };
    collect(values, 0);
    flat = collected;
  }
  return finish(options.dtype === "f64" ? Float64Array.from(flat) : Float32Array.from(flat), shape, options);
}

export function full(shape: Shape, value: number, options: TensorOptions = {}): Tensor {
  const n = sizeOf(shape);
  const data = options.dtype === "f64" ? new Float64Array(n) : new Float32Array(n);
  return finish(value === 0 ? data : data.fill(value), shape, options);
}

export const zeros = (shape: Shape, options?: TensorOptions): Tensor => full(shape, 0, options);
export const ones = (shape: Shape, options?: TensorOptions): Tensor => full(shape, 1, options);

function finish(data: Data, shape: Shape, { requiresGrad = false }: TensorOptions): Tensor {
  const out = new Tensor(data, shape);
  out.requiresGrad = requiresGrad;
  return out;
}

