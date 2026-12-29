import { add } from "./ops/arithmetic.ts";
import { Tensor } from "./tensor.ts";
import { sameShape, show, type Shape } from "./shape.ts";

/**
 * Reverse-mode automatic differentiation.
 *
 * Every operation that touches a tracked tensor leaves a node behind: its inputs, and for each
 * input a function that turns "how much the result matters" into "how much this input matters"
 * (a vector-Jacobian product). Walking the nodes backwards from a loss and applying those
 * functions is the chain rule.
 *
 * Those functions are written with the same operations they differentiate. So the backward walk
 * can itself be recorded, and differentiated again, to any order.
 */
export interface GraphNode {
  name: string;
  inputs: readonly Tensor[];
  /** One function per input. Only the ones that are needed are called. */
  vjps: readonly ((g: Tensor) => Tensor)[];
}

let recording = true;

export function isRecording(): boolean {
  return recording;
}

function withRecording<T>(on: boolean, fn: () => T): T {
  const before = recording;
  recording = on;
  try {
    return fn();
  } finally {
    recording = before;
  }
}

/** Runs `fn` without building a graph: faster, and nothing is kept alive. */
export function noGrad<T>(fn: () => T): T {
  return withRecording(false, fn);
}

/** Wraps an operation's result, attaching a node if any input is tracked. */
export function record(
  name: string,
  data: Float32Array | Float64Array,
  shape: Shape,
  inputs: readonly Tensor[],
  vjps: GraphNode["vjps"],
): Tensor {
  const out = new Tensor(data, shape);
  if (recording && inputs.some((t) => t.requiresGrad)) {
    out.requiresGrad = true;
    out.node = { name, inputs, vjps };
  }
  return out;
}

/** Every tracked tensor `root` was computed from, inputs before the results that use them. */
export function topologicalOrder(root: Tensor): Tensor[] {
  const order: Tensor[] = [];
  const seen = new Set<Tensor>([root]);
  // An explicit stack, because a deep graph would overflow the call stack.
  const stack: { tensor: Tensor; next: number }[] = [{ tensor: root, next: 0 }];
  while (stack.length > 0) {
    const top = stack[stack.length - 1]!;
    const input = top.tensor.node?.inputs[top.next++];
    if (!input) {
      order.push(top.tensor);
      stack.pop();
    } else if (input.requiresGrad && !seen.has(input)) {
      seen.add(input);
      stack.push({ tensor: input, next: 0 });
    }
  }
  return order;
}

/** Walks back from `output` and calls `visit` with the finished gradient of each tensor. */
function propagate(
  output: Tensor,
  seed: Tensor | undefined,
  visit: (t: Tensor, grad: Tensor) => void,
  wanted?: ReadonlySet<Tensor>,
): void {
  if (!output.requiresGrad) {
    throw new Error("This tensor does not depend on anything that requires a gradient.");
  }
  if (!seed && output.size !== 1) {
    throw new Error(
      `Only a single number can be differentiated without a seed, but the shape is ${show(output.shape)}.`,
    );
  }
  const start = seed ?? output.like(1);
  if (!sameShape(start.shape, output.shape)) {
    throw new RangeError(`The seed has shape ${show(start.shape)}, not ${show(output.shape)}.`);
  }
  const order = topologicalOrder(output);
  // When only some inputs are wanted, skip the branches that cannot reach them.
  const relevant = new Set<Tensor>();
  if (wanted) {
    for (const t of order) {
      if (wanted.has(t) || t.node?.inputs.some((i) => relevant.has(i))) relevant.add(t);
    }
  }
  const grads = new Map<Tensor, Tensor>([[output, start]]);
  for (let i = order.length - 1; i >= 0; i--) {
    const t = order[i]!;
    const g = grads.get(t);
    if (!g) continue;
    grads.delete(t);
    visit(t, g);
    t.node?.inputs.forEach((input, j) => {
      if (!input.requiresGrad || (wanted && !relevant.has(input))) return;
      const part = t.node!.vjps[j]!(g);
      const sum = grads.get(input);
      grads.set(input, sum ? add(sum, part) : part);
    });
  }
}

/** Adds d(output)/d(leaf) to the `.grad` of every leaf that asked for one. */
export function backward(output: Tensor, seed?: Tensor): void {
  withRecording(false, () =>
    propagate(output, seed, (t, g) => {
      if (!t.node) t.grad = t.grad ? add(t.grad, g) : g;
    }),
  );
}

export interface GradOptions {
  /** What to multiply the Jacobian by, when the output is not a single number. */
  seed?: Tensor;
  /** Record the backward walk too, so that the gradients can be differentiated again. */
  createGraph?: boolean;
}

/** d(output)/d(each input), returned instead of stored. An unused input gets zeros. */
export function grad(output: Tensor, inputs: readonly Tensor[], options: GradOptions = {}): Tensor[] {
  const found = new Map<Tensor, Tensor>();
  const wanted = new Set(inputs);
  withRecording(options.createGraph ?? false, () =>
    propagate(output, options.seed, (t, g) => void (wanted.has(t) && found.set(t, g)), wanted),
  );
  return inputs.map((t) => found.get(t) ?? t.like(0));
}

/**
 * The Hessian of `f` at `x` times a vector, without ever building the Hessian: differentiate
 * the gradient's dot product with `v`. Costs a small multiple of one gradient.
 */
export function hvp(f: (x: Tensor) => Tensor, x: Tensor, v: Tensor): Tensor {
  const at = x.detach().track();
  return withRecording(true, () => {
    const [g] = grad(f(at), [at], { createGraph: true });
    // A gradient that no longer depends on x (a linear f) has no curvature.
    return g!.requiresGrad ? grad(g!.mul(v).sum(), [at])[0]! : at.like(0).detach();
  });
}

/** The full matrix of second derivatives of `f` at `x`, one Hessian-vector product per column. */
export function hessian(f: (x: Tensor) => Tensor, x: Tensor): Tensor {
  const n = x.size;
  const out = x.data instanceof Float64Array ? new Float64Array(n * n) : new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    const unit = x.like(0).detach();
    unit.data[i] = 1;
    out.set(hvp(f, x, unit).data, i * n);
  }
  return new Tensor(out, [n, n]);
}
