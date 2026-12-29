import { describe, expect, test } from "vitest";
import { Race, type RacerId } from "../src/labs/optimizers/race.ts";
import { curvature, heights, SURFACES } from "../src/labs/optimizers/surfaces.ts";

// The page makes claims about each landscape. These keep them true.
const surface = (id: string) => SURFACES.find((s) => s.id === id)!;
const race = (id: string, steps: number, speed = 1) => {
  const r = new Race(surface(id), surface(id).start, speed);
  for (let i = 0; i < steps; i++) r.step();
  const of = (who: RacerId) => r.racers.find((x) => x.id === who)!;
  return { of, end: (who: RacerId) => of(who).path.slice(-2) as [number, number] };
};

describe("the ravine", () => {
  test("is thirty times steeper across than along", () => {
    const { bends } = curvature(surface("ravine"), -9, 2.6);
    expect(bends[0] / bends[1]).toBeCloseTo(30, 8);
  });
  test("makes plain descent zigzag, while Newton needs one step", () => {
    const ys = race("ravine", 8).of("sgd").path.filter((_, i) => i % 2 === 1);
    for (let i = 1; i < ys.length; i++) expect(Math.sign(ys[i]!)).toBe(-Math.sign(ys[i - 1]!));
    expect(race("ravine", 1).of("newton").height).toBeLessThan(1e-20);
  });
  test("throws plain descent out when the learning rate is too high", () => {
    expect(race("ravine", 200, 1.5).of("sgd").height).toBeGreaterThan(1e6);
  });
});

test("everyone but Newton gets off the saddle, and Newton walks into it", () => {
  const { of, end } = race("saddle", 400);
  expect(Math.hypot(...end("newton"))).toBeLessThan(0.01);
  for (const id of ["sgd", "momentum", "rmsprop", "adam"] as const) expect(of(id).height).toBeLessThan(-0.7);
});

test("the curved valley is found quickly by all, and its end is reached by most", () => {
  const early = race("banana", 60);
  for (const id of ["sgd", "momentum", "rmsprop", "adam"] as const) expect(early.of(id).height).toBeLessThan(0.75);
  expect(race("banana", 400).of("momentum").height).toBeLessThan(0.01);
});

test("the four wells are all equally deep", () => {
  for (const [x, y] of [[3, 2], [-2.805118, 3.131312], [-3.77931, -3.283186], [3.584428, -1.848126]] as const) {
    const c = curvature(surface("wells"), x, y);
    expect(c.height).toBeLessThan(1e-8);
    expect(c.bends[1]).toBeGreaterThan(0);
  }
});

test("the map is the right way up", () => {
  const s = surface("banana");
  const z = heights(s, 4, 4);
  const [left, right, bottom, top] = s.view;
  expect(z[0]).toBeCloseTo(curvature(s, left + (right - left) / 8, top - (top - bottom) / 8).height, 5);
});
