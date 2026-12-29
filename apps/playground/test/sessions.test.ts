import { Random } from "chainrule";
import { describe, expect, test } from "vitest";
import { History } from "../src/engine/history.ts";
import { AdditionSession, HOURS, practice, waves } from "../src/labs/addition/session.ts";
import { centre } from "../src/labs/digits/data.ts";
import { DigitsSession } from "../src/labs/digits/session.ts";
import { DATASETS, sample } from "../src/labs/shapes/datasets.ts";
import { AREA, HandwritingSession, SHEET } from "../src/labs/handwriting/session.ts";
import { clean, LookupSession, repeatingRow } from "../src/labs/lookup/session.ts";
import { fromLink, START, toLink, type Settings } from "../src/labs/shapes/link.ts";
import { ShapesSession, type ShapesConfig } from "../src/labs/shapes/session.ts";
import { milestones, TextSession, type Piece } from "../src/labs/text/session.ts";
import { compact, percent, ticks } from "../src/ui/format.ts";

test("a saved network carries on where it was", async () => {
  const [trained, copy] = [new LookupSession({ layers: 2, seed: 4 }), new LookupSession({ layers: 2, seed: 9 })];
  for (let i = 0; i < 3; i++) await trained.step();
  expect(copy.load(trained.save(true))).toBe(3);
  expect(copy.frame().surprise).toBe(trained.frame().surprise);
  expect(copy.frame().history).toEqual(JSON.parse(
    JSON.stringify(trained.frame().history, (_, v) => (typeof v === "number" ? Number(v.toPrecision(4)) : v)),
  ));
});

describe("addition", () => {
  test("half of the sums are practised, and a sum is never practised one way round only", () => {
    const seen = practice(new Random(3));
    expect(seen.reduce((n, v) => n + v, 0) / seen.length).toBeCloseTo(0.5, 1);
    for (let i = 0; i < seen.length; i++) {
      expect(seen[i]).toBe(seen[(i % HOURS) * HOURS + Math.floor(i / HOURS)]);
    }
  });

  test("a wave put into the vectors is found, and nothing else", () => {
    const vectors = new Float32Array(HOURS * 2);
    for (let n = 0; n < HOURS; n++) {
      vectors[2 * n] = 3 + 2 * Math.cos((2 * Math.PI * 7 * n) / HOURS);
      vectors[2 * n + 1] = 2 * Math.sin((2 * Math.PI * 7 * n) / HOURS);
    }
    const [first, second] = waves(vectors);
    expect(first!.turns).toBe(7);
    expect(first!.share).toBeCloseTo(1, 6);
    expect(second!.share).toBeCloseTo(0, 6);
    expect(first!.cos[0]).toBeCloseTo(2, 5);
    expect(first!.sin[1]).toBeCloseTo(2, 5);
  });

  test("it learns by heart first, then how to add, and adds with its circles", async () => {
    const session = new AdditionSession({ decay: 3, seed: 1 });
    const right = (parts: "all" | "clocks" | "rest") => {
      session.tell({ a: 1, b: 2, parts });
      return session.frame().right;
    };
    for (let i = 0; i < 150; i++) await session.step();
    expect(right("all").seen).toBeGreaterThan(0.99);
    expect(right("all").unseen).toBeLessThan(0.05);
    for (let i = 0; i < 700; i++) await session.step();
    expect(right("all").unseen).toBeGreaterThan(0.95);
    expect(right("clocks").unseen).toBeGreaterThan(0.85);
    expect(right("rest").unseen).toBeLessThan(0.15);
    // Looking without some parts changes nothing for good.
    expect(right("all").unseen).toBeGreaterThan(0.95);
    expect(session.frame().answers[0]!.sum).toBe(3);
  });
});

describe("links", () => {
  const read = (text: string): Settings => fromLink(new URLSearchParams(text));

  test("the opening settings need no link", () => {
    expect(toLink(START)).toBe("");
    expect(read("")).toEqual(START);
  });

  test("a link brings back the settings it was made from", () => {
    const settings: Settings = {
      source: "drawn", noise: 0.1, hidden: [3, 8], activation: "relu", optimizer: "sgd", rate: 7, seed: 12,
      drawn: { xy: Float32Array.of(-1, 0.25, 0, 1), label: Float32Array.of(1, 0) },
    };
    expect(read(toLink(settings))).toEqual(settings);
  });

  test.each([
    "points=stars", "layers=9", "layers=1-2-3-4-5", "layers=", "noise=7", "noise=x", "seed=-1", "seed=1.5", "rate=5", "activation=__proto__",
    "at=500.0.1", "at=1.2", "at=",
  ])("nonsense is ignored: %s", (text) => {
    expect(read(text)).toEqual(START);
  });
});

describe("shapes", () => {
  const config = (more: Partial<ShapesConfig>): ShapesConfig => {
    const rng = new Random(11);
    return {
      hidden: [8, 8, 6], activation: "tanh", optimizer: "adam", lr: 0.02, seed: START.seed,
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

  test("learns, reports honestly and explains itself", async () => {
    const session = new DigitsSession({ data: { pixels, labels, train, test: test_ }, seed: 1, lr: 3e-3 });
    expect(session.frame().accuracy).toBeLessThan(0.4);
    for (let i = 0; i < 60; i++) await session.step();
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

describe("handwriting", () => {
  // Digit d is a bar at height 2d + 4, moved sideways a little from picture to picture.
  const train = 300;
  const pixels = new Uint8Array(train * 784);
  const labels = Uint8Array.from({ length: train }, (_, i) => i % 10);
  labels.forEach((d, i) => {
    for (const row of [2 * d + 4, 2 * d + 5]) pixels.fill(255, i * 784 + row * 28 + 2 + (i % 7), i * 784 + row * 28 + 18 + (i % 7));
  });
  const session = new HandwritingSession({ data: { pixels, labels, train, test: 0 }, seed: 1 });

  test("learns to write what it is asked for", async () => {
    session.tell({ digits: [7, 0, 7], noise: 1, steps: 8, guidance: 1 });
    const before = session.frame();
    expect(before.recognised).toBeLessThan(SHEET / 2);
    for (let i = 0; i < 250; i++) await session.step();
    const frame = session.frame();
    expect(frame.recognised).toBeGreaterThan(SHEET * 0.9);
    expect(frame.stages).toHaveLength(9 * 3 * AREA);
    // The bar of a 7 fills row 9 of 14.
    const written = frame.stages.subarray(8 * 3 * AREA);
    const row = (digit: number, y: number): number =>
      written.slice(digit * AREA + y * 14, digit * AREA + (y + 1) * 14).reduce((a, b) => a + b);
    const darkest = [0, 1, 2].map((d) => Array.from({ length: 14 }, (_, y) => row(d, y)).reduce((best, v, y, all) => (v > all[best]! ? y : best), 0));
    expect(darkest).toEqual([9, 2, 9]);
  });

  test("the same wish gives the same picture, and other noise another", () => {
    const write = (noise: number): Float32Array => {
      session.tell({ digits: [3], noise, steps: 4, guidance: 2 });
      return session.frame().stages;
    };
    expect(write(1)).toEqual(write(1));
    expect(write(2)).not.toEqual(write(1));
  });

  test("an empty wish is fine", () => {
    session.tell({ digits: [], noise: 1, steps: 4, guidance: 2 });
    expect(session.frame().stages).toHaveLength(0);
  });
});

describe("lookup", () => {
  test("rows repeat with their own period", () => {
    const rng = new Random(1);
    const periods = Array.from({ length: 40 }, () => {
      const { tokens, period } = repeatingRow(rng, 26, 33);
      tokens.slice(period).forEach((t, i) => expect(t).toBe(tokens[i]));
      return period;
    });
    expect([Math.min(...periods), Math.max(...periods)]).toEqual([6, 20]);
  });

  test("learns to look things up, and cannot without one head of the first layer", async () => {
    const session = new LookupSession({ layers: 2, seed: 4 });
    const look = (removed: { layer: number; head: number }[]) => {
      session.tell({ text: "GOLDFISHGOLDFI", removed });
      return session.frame();
    };
    expect(look([]).right).toBeLessThan(0.15);
    for (let i = 0; i < 450; i++) await session.step();
    const whole = look([]);
    expect(whole.right).toBeGreaterThan(0.7);
    expect(whole.guesses.slice(8).map((g) => g.letter).join("")).toBe("OLDFIS");
    expect(whole.jobs[1]!.every((head) => head.lookup > 0.35 && head.previous < 0.05)).toBe(true);
    const damage = [0, 1, 2, 3].map((head) => look([{ layer: 0, head }]).surprise - whole.surprise);
    expect(Math.max(...damage)).toBeGreaterThan(0.5);
    // Looking without a head changes nothing about the network.
    expect(look([])).toEqual(whole);
  });

  test("keeps only letters, and is fine with none", () => {
    expect(clean("héllo, World 7")).toBe("HLLOWORLD");
    const session = new LookupSession({ layers: 1, seed: 1 });
    expect(session.frame().guesses).toEqual([]);
  });
});

describe("text", () => {
  const text = "the cat sat on the mat. ".repeat(120);

  test("learns a rhyme by heart and can say what comes next", async () => {
    const session = new TextSession({ text, seed: 1 });
    for (let i = 0; i < 120; i++) await session.step();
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

  test("while paused it finishes its piece, and writes another only when asked", async () => {
    const session = new TextSession({ text: "to be or not to be. ".repeat(200), seed: 1 });
    while (session.busy) session.frame();
    const { text } = session.frame().writing;
    expect(session.frame().writing.text).toBe(text);
    expect(session.frame().earlier).toEqual([]);
    session.tell({ again: true });
    expect(session.busy).toBe(true);
    while (session.busy) session.frame();
    expect(session.frame().writing.text).not.toBe(text);
    await session.step();
    expect(session.frame().earlier).toHaveLength(1);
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
