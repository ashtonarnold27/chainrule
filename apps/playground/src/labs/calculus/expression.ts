import { tensor, type Tensor } from "chainrule";

/**
 * Reads a formula like `tanh(w * x + b)^2`.
 *
 *   sum     = product (("+" | "-") product)*
 *   product = signed (("*" | "/") signed)*
 *   signed  = "-" signed | power
 *   power   = atom ("^" signed)?          so -x^2 is -(x^2), and 2^3^2 is 2^(3^2)
 *   atom    = number | name | name "(" sum ")" | "(" sum ")"
 */
export type Expression =
  | { kind: "number"; value: number }
  | { kind: "variable"; name: string }
  | { kind: "negate"; of: Expression }
  | { kind: "call"; name: FunctionName; of: Expression }
  | { kind: "binary"; op: "+" | "-" | "*" | "/"; left: Expression; right: Expression }
  | { kind: "power"; base: Expression; exponent: number };

const functions = {
  sin: (x: Tensor) => x.sin(),
  cos: (x: Tensor) => x.cos(),
  tanh: (x: Tensor) => x.tanh(),
  exp: (x: Tensor) => x.exp(),
  log: (x: Tensor) => x.log(),
  sqrt: (x: Tensor) => x.sqrt(),
  relu: (x: Tensor) => x.relu(),
  sigmoid: (x: Tensor) => x.sigmoid(),
};
export type FunctionName = keyof typeof functions;
export const FUNCTIONS = Object.keys(functions) as FunctionName[];

export class FormulaError extends Error {}

export function parse(source: string): Expression {
  const tokens = [...source.matchAll(/\s*(?:(\d+\.?\d*|\.\d+)|([a-z]\w*)|(\S))/gi)].map((m) => m[1] ?? m[2] ?? m[3]!);
  let at = 0;
  const peek = (): string | undefined => tokens[at];
  const accept = (...wanted: string[]): string | null => (wanted.includes(tokens[at]!) ? tokens[at++]! : null);
  const close = (): void => {
    if (!accept(")")) throw new FormulaError("A bracket is not closed.");
  };

  const sum = (): Expression => {
    let left = product();
    for (let op; (op = accept("+", "-")); ) left = { kind: "binary", op: op as "+", left, right: product() };
    return left;
  };
  const product = (): Expression => {
    let left = signed();
    for (let op; (op = accept("*", "/")); ) left = { kind: "binary", op: op as "*", left, right: signed() };
    return left;
  };
  const signed = (): Expression => (accept("-") ? { kind: "negate", of: signed() } : power());
  const power = (): Expression => {
    const base = atom();
    if (!accept("^")) return base;
    const exponent = constant(signed());
    if (exponent === null) throw new FormulaError("An exponent has to be a plain number.");
    return { kind: "power", base, exponent };
  };
  const atom = (): Expression => {
    const token = peek();
    if (token === undefined) throw new FormulaError("The formula stops too early.");
    at++;
    if (/^[\d.]/.test(token) && token !== ".") return { kind: "number", value: Number(token) };
    if (token === "(") {
      const inside = sum();
      close();
      return inside;
    }
    if (/^[a-z]/i.test(token)) {
      if (!accept("(")) {
        if (token in functions) throw new FormulaError(`Write ${token}(…) with brackets.`);
        return { kind: "variable", name: token };
      }
      if (!Object.hasOwn(functions, token)) {
        throw new FormulaError(`There is no function called ${token}. Use ${FUNCTIONS.join(", ")}.`);
      }
      const of = sum();
      close();
      return { kind: "call", name: token as FunctionName, of };
    }
    throw new FormulaError(`“${token}” does not belong here.`);
  };

  const result = sum();
  if (at < tokens.length) throw new FormulaError(`“${tokens[at]}” does not belong here.`);
  return result;
}

/** The value of an expression without variables, or null. */
function constant(e: Expression): number | null {
  if (e.kind === "number") return e.value;
  if (e.kind === "negate") {
    const inner = constant(e.of);
    return inner === null ? null : -inner;
  }
  if (e.kind === "power") {
    const base = constant(e.base);
    return base === null ? null : base ** e.exponent;
  }
  if (e.kind === "binary") {
    const [a, b] = [constant(e.left), constant(e.right)];
    if (a === null || b === null) return null;
    return e.op === "+" ? a + b : e.op === "-" ? a - b : e.op === "*" ? a * b : a / b;
  }
  return null;
}

export function variables(e: Expression): string[] {
  const names = new Set<string>();
  const visit = (x: Expression): void => {
    if (x.kind === "variable") names.add(x.name);
    else if (x.kind === "binary") {
      visit(x.left);
      visit(x.right);
    } else if (x.kind === "power") visit(x.base);
    else if (x.kind !== "number") visit(x.of);
  };
  visit(e);
  return [...names].toSorted();
}

/** Computes the expression with the library, which records the graph on the way. */
export function evaluate(e: Expression, values: ReadonlyMap<string, Tensor>): Tensor {
  switch (e.kind) {
    case "number": return tensor(e.value, { dtype: "f64" });
    case "variable": return values.get(e.name)!;
    case "negate": return evaluate(e.of, values).neg();
    case "call": return functions[e.name](evaluate(e.of, values));
    case "power": return evaluate(e.base, values).pow(e.exponent);
    case "binary": {
      const [a, b] = [evaluate(e.left, values), evaluate(e.right, values)];
      return e.op === "+" ? a.add(b) : e.op === "-" ? a.sub(b) : e.op === "*" ? a.mul(b) : a.div(b);
    }
  }
}
