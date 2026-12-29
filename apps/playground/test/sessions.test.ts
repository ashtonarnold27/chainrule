import { Random } from "chainrule";
import { describe, expect, test } from "vitest";
import { History } from "../src/engine/history.ts";
import { centre } from "../src/labs/digits/data.ts";
import { DigitsSession } from "../src/labs/digits/session.ts";
import { DATASETS, sample } from "../src/labs/shapes/datasets.ts";
import { ShapesSession, type ShapesConfig } from "../src/labs/shapes/session.ts";
import { milestones, TextSession, type Piece } from "../src/labs/text/session.ts";
import { compact, percent, ticks } from "../src/ui/format.ts";

describe("shapes", () => {
  const config = (more: Partial<ShapesConfig>): ShapesConfig => {
    const rng = new Random(11);
    return {
      hidden: [8, 8, 6], activation: "tanh", optimizer: "adam", lr: 0.02, seed: 3,
      train: sample("spirals", 260, 0.02, rng), test: sample("spirals", 200, 0.02, rng), ...more,
    };
  };

  test.each(DATASETS)("the opening network learns $title", ({ name }) => {
    const rng = new Random(11);
    const session = new ShapesSession(config({ train: sample(name, 260, 0.02, rng), test: sample(name, 200, 0.02, rng) }));
    for (let i = 0; i < 3000; i++) session.step();
    expect(session.frame().testAccuracy).toBeGreaterThan(0.95);
  });

  test("looking does not change what is learned", () => {
    const [watched, alone] = [new ShapesSession(config({})), new ShapesSession(config({}))];
    for (let i = 0; i < 100; i++) {
      watched.step();
      watched.frame();
      alone.step();
    }
    expect(watched.frame()).toEqual(alone.frame());
  });

  test("the picture has its corners where the points have theirs", () => {
    const corner = { xy: Float32Array.of(-0.8, 0.8, 0.8, -0.8), label: Float32Array.of(1, 0) };
    const session = new ShapesSession(config({ train: corner, test: null, hidden: [4] }));
    for (let i = 0; i < 300; i++) session.step();
    const { field } = session.frame();
    expect(field[0]).toBeGreaterThan(0.5);
    expect(field.at(-1)).toBeLessThan(-0.5);
  });

  test("points can be added while it runs", () => {
    const session = new ShapesSession(config({ train: { xy: new Float32Array(0), label: new Float32Array(0) }, test: null }));
    session.step();
    expect(session.frame().accuracy).toBeNaN();
    session.tell({ train: { xy: Float32Array.of(0.5, 0.5), label: Float32Array.of(1) } });
    for (let i = 0; i < 50; i++) session.step();
    expect(session.frame().accuracy).toBe(1);
  });
});

describe("digits", () => {
  // Stand-ins for digits: digit d is a bar at height 2d + 4, so that no download is needed.
  const [train, test_] = [400, 100];
  const pixels = new Uint8Array((train + test_) * 784);
  const labels = Uint8Array.from({ length: train + test_ }, (_, i) => i % 10);
  labels.forEach((d, i) => pixels.fill(255, i * 784 + (2 * d + 4) * 28 + 5, i * 784 + (2 * d + 4) * 28 + 23));

  test("learns, reports honestly and explains itself", () => {
    const session = new DigitsSession({ data: { pixels, labels, train, test: test_ }, seed: 1, lr: 3e-3 });
    expect(session.frame().accuracy).toBeLessThan(0.4);
    for (let i = 0; i < 60; i++) session.step();
    session.tell({ look: Float32Array.from(pixels.subarray(0, 784), (v) => v / 255) });
    const frame = session.frame();
    expect(frame.accuracy).toBe(1 - frame.mistakeCount / test_);
    expect(frame.accuracy).toBeGreaterThan(0.95);
    expect(frame.guess[0]).toBeGreaterThan(0.8);
    expect(frame.guess.reduce((a, b) => a + b)).toBeCloseTo(1, 5);
    // Only pixels with ink can count as evidence.
    frame.evidence.forEach((v, i) => pixels[i] === 0 && expect(Math.abs(v)).toBe(0));
  });

  test("a small drawing in a corner is centred and enlarged like the training digits", () => {
    const ink = new Float32Array(100 * 100);
    for (let y = 5; y < 25; y++) ink.fill(1, y * 100 + 70, y * 100 + 80);
    const out = centre(ink, 100);
    const rows = Array.from({ length: 28 }, (_, y) => out.slice(y * 28, (y + 1) * 28).some((v) => v > 0.5));
    expect([rows.indexOf(true), rows.lastIndexOf(true)]).toEqual([4, 23]);
    const mean = out.reduce((s, v, i) => s + v * ((i % 28) + 0.5), 0) / out.reduce((s, v) => s + v, 0);
    expect(mean).toBeCloseTo(14, 1);
  });

  test("an empty pad stays empty", () => {
    expect(centre(new Float32Array(100), 10).every((v) => v === 0)).toBe(true);
  });
});

describe("text", () => {
  const text = "the cat sat on the mat. ".repeat(120);

  test("learns a rhyme by heart and can say what comes next", () => {
    const session = new TextSession({ text, seed: 1 });
    for (let i = 0; i < 120; i++) session.step();
    session.tell({ prompt: "the cat s§a" });
    const frame = session.frame();
    expect(frame.prompt).toBe("the cat sa");
    expect(frame.next.at(-1)![0]!.char).toBe("t");
    expect(frame.next.at(-1)![0]!.probability).toBeGreaterThan(0.9);
    expect(frame.history.series.train!.at(-1)).toBeLessThan(frame.frequency);
    expect(frame.attention).toHaveLength(2);
    // Every row of attention shares out exactly one.
    const n = frame.prompt.length;
    expect(frame.attention[0]![0]!.slice(-n).reduce((a, b) => a + b)).toBeCloseTo(1, 5);
  });

  test("earlier pieces reach back to the first one, however long it runs", () => {
    let pieces: Piece[] = [];
    for (let from = 0; from < 4000; from += 40) {
      pieces = milestones([{ from, to: from + 39, text: "" }, ...pieces]);
      expect(pieces[0]!.from).toBe(from);
      expect(pieces.at(-1)!.from).toBe(0);
      expect(pieces.length).toBeLessThanOrEqual(10);
    }
    expect(pieces.length).toBeGreaterThan(4);
  });

  test("refuses a text that is too short", () => {
    expect(() => new TextSession({ text: "hi", seed: 1 })).toThrow(/too short/);
  });

  test("an empty prompt is fine", () => {
    expect(new TextSession({ text, seed: 1 }).frame().attention).toEqual([]);
  });
});

test("a long history keeps its shape in little room", () => {
  const history = new History(["loss"], 100);
  for (let i = 0; i < 10_000; i++) history.add(i, { loss: i });
  const { steps, series } = history.view();
  expect(steps.length).toBeLessThan(100);
  expect(steps[0]).toBe(0);
  expect(steps.at(-1)).toBeGreaterThan(9700);
  expect(series.loss).toEqual(steps);
  expect(new Set(steps.slice(1).map((s, i) => s - steps[i]!)).size).toBe(1);
});

test("numbers are written as people write them", () => {
  expect(percent(0.9996)).toBe("99.9%");
  expect(percent(1)).toBe("100%");
  expect(percent(0.947)).toBe("95%");
  expect(compact(-0.000012)).toBe("−1.2e−5");
  expect(compact(1234.5)).toBe("1230");
  expect(ticks(4.13)).toEqual([0, 2, 4, 6]);
  expect(ticks(NaN)).toEqual([0, 1]);
});
