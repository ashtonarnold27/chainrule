export type Shape = readonly number[];

export function sizeOf(shape: Shape): number {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

export function sameShape(a: Shape, b: Shape): boolean {
  return a.length === b.length && a.every((d, i) => d === b[i]);
}

export function show(shape: Shape): string {
  return `[${shape.join(", ")}]`;
}

/** Row-major strides: how far apart neighbours along each axis sit in memory. */
export function stridesOf(shape: Shape): number[] {
  const strides = new Array<number>(shape.length);
  for (let i = shape.length - 1, step = 1; i >= 0; i--) {
    strides[i] = step;
    step *= shape[i]!;
  }
  return strides;
}

/** Turns -1 into the last axis, and so on. */
export function normalizeAxis(axis: number, rank: number): number {
  const a = axis < 0 ? axis + rank : axis;
  if (!Number.isInteger(a) || a < 0 || a >= rank) {
    throw new RangeError(`Axis ${axis} does not exist in a tensor of rank ${rank}.`);
  }
  return a;
}

/** The shape two operands stretch to: trailing axes line up, and an axis of 1 repeats. */
export function broadcastShape(a: Shape, b: Shape): number[] {
  const rank = Math.max(a.length, b.length);
  const out = new Array<number>(rank);
  for (let i = 1; i <= rank; i++) {
    const x = a[a.length - i] ?? 1;
    const y = b[b.length - i] ?? 1;
    if (x !== y && x !== 1 && y !== 1) {
      throw new RangeError(`Shapes ${show(a)} and ${show(b)} do not line up.`);
    }
    out[rank - i] = x === 1 ? y : x;
  }
  return out;
}

/** Strides for reading `from` as if it had shape `to`: a repeated axis does not move. */
export function broadcastStrides(from: Shape, to: Shape): number[] {
  const strides = stridesOf(from);
  const lead = to.length - from.length;
  return to.map((d, i) => (i < lead || (from[i - lead] === 1 && d !== 1) ? 0 : strides[i - lead]!));
}

/**
 * Visits every row (a run along the last axis) of `shape`, giving its position under `strides`.
 * The caller writes the inner loop itself, so that it compiles to a tight one.
 */
export function forEachRow(
  shape: Shape,
  strides: readonly number[],
  visit: (row: number, offset: number) => void,
): void {
  const outer = shape.length - 1;
  if (outer < 0) return visit(0, 0);
  const index = new Array<number>(outer).fill(0);
  const rows = sizeOf(shape.slice(0, outer));
  let offset = 0;
  for (let row = 0; row < rows; row++) {
    visit(row, offset);
    for (let axis = outer - 1; axis >= 0; axis--) {
      offset += strides[axis]!;
      if (++index[axis]! < shape[axis]!) break;
      offset -= strides[axis]! * shape[axis]!;
      index[axis] = 0;
    }
  }
}
