import { grad, hessian, tensor, type Tensor } from "chainrule";
import { evaluate, variables, type Expression } from "./expression.ts";

export interface Vertex {
  id: number;
  /** What it does (`+`, `sin`) or is called (`x`). */
  label: string;
  value: number;
  /** How much the result changes per unit of change here. NaN for a constant. */
  gradient: number;
  column: number;
  row: number;
}

export interface Edge {
  from: number;
  to: number;
  /** How much `to` changes per unit of change in `from`, taken alone. */
  slope: number;
}

export interface Diagram {
  vertices: Vertex[];
  edges: Edge[];
  /** Ids in the order the backward pass finishes them, the result first. */
  order: number[];
  columns: number;
  rows: number;
  names: string[];
  first: number[];
  second: number[][];
}

const SYMBOLS: Record<string, string> = { add: "+", sub: "−", mul: "×", div: "÷", neg: "−", pow: "^" };

/** Evaluates the formula, reads the graph that the library recorded, and lays it out. */
export function diagram(e: Expression, at: Readonly<Record<string, number>>): Diagram {
  const names = variables(e);
  const leaves = new Map(names.map((n) => [n, tensor(at[n] ?? 1, { dtype: "f64" }).track()]));
  const result = evaluate(e, leaves);

  // Depth-first, inputs before results. Unlike the library's own walk, this keeps constants too.
  const all: Tensor[] = [];
  const seen = new Set<Tensor>();
  const visit = (t: Tensor): void => {
    if (seen.has(t)) return;
    seen.add(t);
    t.node?.inputs.forEach(visit);
    all.push(t);
  };
  visit(result);
  const id = new Map(all.map((t, i) => [t, i]));
  const tracked = all.filter((t) => t.requiresGrad);
  const gradients = new Map(
    result.requiresGrad ? grad(result, tracked).map((g, i) => [tracked[i]!, g.item()] as const) : [],
  );
  const nameOf = new Map([...leaves].map(([n, t]) => [t, n]));

  // A column to the right of all of its inputs; leaves right beside their first use.
  const column = new Map<Tensor, number>();
  for (const t of all) column.set(t, t.node ? 1 + Math.max(...t.node.inputs.map((i) => column.get(i)!)) : 0);
  for (const t of all) {
    if (t.node) continue;
    const uses = all.filter((u) => u.node?.inputs.includes(t));
    if (uses.length > 0) column.set(t, Math.min(...uses.map((u) => column.get(u)!)) - 1);
  }
  const rows = arrange(all, column);

  const vertices = all.map((t, i): Vertex => ({
    id: i,
    label: nameOf.get(t) ?? (t.node ? (SYMBOLS[t.node.name] ?? t.node.name) : "constant"),
    value: t.item(),
    gradient: gradients.get(t) ?? NaN,
    column: column.get(t)!,
    row: rows.get(t)!,
  }));
  const edges = all.flatMap((t, to) =>
    (t.node?.inputs ?? []).map((input, k): Edge => ({
      from: id.get(input)!,
      to,
      // The rule for this input alone, asked with a weight of one, is the local slope.
      slope: input.requiresGrad ? t.node!.vjps[k]!(t.like(1)).item() : NaN,
    })),
  );
  const point = tensor(names.length > 0 ? names.map((n) => at[n] ?? 1) : [0], { dtype: "f64" });
  const whole = (p: Tensor): Tensor =>
    evaluate(e, new Map(names.map((n, i) => [n, p.slice(0, i, i + 1).reshape()])));
  const bends = result.requiresGrad ? (hessian(whole, point).toArray() as number[][]) : [];
  return {
    vertices, edges, names,
    order: tracked.toReversed().map((t) => id.get(t)!),
    columns: Math.max(...column.values()) + 1,
    rows: Math.max(...rows.values()) + 1,
    first: names.map((n) => gradients.get(leaves.get(n)!) ?? 0),
    second: bends,
  };
}

/** Places each vertex near the average height of its neighbours, a few sweeps over, without overlaps. */
function arrange(all: readonly Tensor[], column: ReadonlyMap<Tensor, number>): Map<Tensor, number> {
  const byColumn = Map.groupBy(all, (t) => column.get(t)!);
  const row = new Map<Tensor, number>();
  for (const list of byColumn.values()) list.forEach((t, i) => row.set(t, i - (list.length - 1) / 2));
  const neighbours = (t: Tensor): Tensor[] => [
    ...(t.node?.inputs ?? []),
    ...all.filter((u) => u.node?.inputs.includes(t)),
  ];
  for (let sweep = 0; sweep < 8; sweep++) {
    for (const list of byColumn.values()) {
      const wish = new Map(list.map((t) => {
        const near = neighbours(t);
        return [t, near.length === 0 ? 0 : near.reduce((s, n) => s + row.get(n)!, 0) / near.length];
      }));
      const sorted = list.toSorted((a, b) => wish.get(a)! - wish.get(b)!);
      const placed = sorted.map((t) => wish.get(t)!);
      for (let i = 1; i < placed.length; i++) placed[i] = Math.max(placed[i]!, placed[i - 1]! + 1);
      const shift = sorted.reduce((s, t, i) => s + wish.get(t)! - placed[i]!, 0) / sorted.length;
      sorted.forEach((t, i) => row.set(t, placed[i]! + shift));
    }
  }
  const top = Math.min(...row.values());
  for (const [t, r] of row) row.set(t, r - top);
  return row;
}
