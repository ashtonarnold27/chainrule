import * as fc from "fast-check";
import { tensor } from "chainrule";
import { describe, expect, test } from "vitest";
import { evaluate, FormulaError, parse, variables } from "../src/labs/calculus/expression.ts";
import { diagram } from "../src/labs/calculus/graph.ts";

const value = (formula: string, at: Record<string, number> = {}): number =>
  evaluate(parse(formula), new Map(Object.entries(at).map(([n, v]) => [n, tensor(v, { dtype: "f64" })]))).item();

describe("formulas", () => {
  test.each([
    ["1 + 2 * 3", 7],
    ["(1 + 2) * 3", 9],
    ["8 - 3 - 2", 3],
    ["8 / 4 / 2", 1],
    ["-2^2", -4],
    ["(-2)^2", 4],
    ["2^3^2", 512],
    ["2^-1", 0.5],
    ["2 * -3", -6],
    [".5 + 1.", 1.5],
    ["exp(log(5))", 5],
    ["relu(-3) + sigmoid(0)", 0.5],
  ])("%s", (formula, expected) => expect(value(formula)).toBeCloseTo(expected, 12));

  test("variables are found once each, in order", () => {
    expect(variables(parse("tanh(w*x + b) + x^2"))).toEqual(["b", "w", "x"]);
  });

  test.each([
    ["", /too early/], ["1 +", /too early/], ["(1", /not closed/], ["1 2", /“2” does not belong/],
    ["foo(1)", /no function called foo/], ["toString(1)", /no function called toString/], ["sin", /with brackets/],
    ["x^y", /plain number/], ["1 $ 2", /“\$”/], [")", /“\)”/], [".", /“\.”/],
  ])("%j is explained, not crashed on", (formula, message) => {
    expect(() => parse(formula)).toThrow(FormulaError);
    expect(() => parse(formula)).toThrow(message);
  });

  test("no input at all makes the parser fail in an unexpected way", () => {
    fc.assert(
      fc.property(fc.array(fc.constantFrom("x", "2", "+", "-", "*", "/", "^", "(", ")", "sin", " ", ".", "é")), (parts) => {
        try {
          diagram(parse(parts.join("")), {});
        } catch (error) {
          expect(error).toBeInstanceOf(FormulaError);
        }
      }),
      { numRuns: 2000 },
    );
  });
});

describe("the graph", () => {
  test("shows the values and gradients of a neuron", () => {
    const d = diagram(parse("tanh(w*x + b)"), { w: 0.8, x: 1.5, b: -0.5 });
    const slope = 1 - Math.tanh(0.7) ** 2;
    expect(d.names).toEqual(["b", "w", "x"]);
    [slope, 1.5 * slope, 0.8 * slope].forEach((g, i) => expect(d.first[i]).toBeCloseTo(g, 12));
    expect(d.second[0]![0]).toBeCloseTo(-2 * Math.tanh(0.7) * slope, 12);
    expect(d.vertices.map((v) => v.label)).toEqual(["w", "x", "×", "b", "+", "tanh"]);
  });

  test("a value used twice keeps both of its edges", () => {
    const d = diagram(parse("x*x"), { x: 3 });
    expect(d.edges.map((e) => e.slope)).toEqual([3, 3]);
    expect(d.first).toEqual([6]);
  });

  test("the backward pass reaches a vertex only after everything it feeds", () => {
    const d = diagram(parse("sin(x*y) + x^2 / y"), { x: 1, y: 2 });
    const turn = new Map(d.order.map((id, i) => [id, i]));
    for (const e of d.edges) if (turn.has(e.from)) expect(turn.get(e.from)).toBeGreaterThan(turn.get(e.to)!);
  });

  test("no two vertices share a place", () => {
    const d = diagram(parse("exp(-(x^2 + y^2)) * sin(x*y) + x/y - 3*x"), { x: 1, y: 2 });
    for (const a of d.vertices) {
      for (const b of d.vertices) {
        if (a !== b && a.column === b.column) expect(Math.abs(a.row - b.row)).toBeGreaterThan(0.99);
      }
    }
  });
});
