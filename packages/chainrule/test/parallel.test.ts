import { Worker } from "node:worker_threads";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { Adam, Crew, crossEntropy, Linear, Random, Tensor, type Port, type Task } from "../src/index.ts";

interface Shard {
  x: number[];
  y: number[];
}
const linear = (rng: Random): Task<Shard> => {
  const model = new Linear(3, 4, rng);
  return {
    parameters: model.parameters(),
    loss: ({ x, y }) => crossEntropy(model.forward(new Tensor(Float32Array.from(x), [y.length, 3])), y),
  };
};
const batch = (rng: Random, rows: number): Shard => ({
  x: Array.from({ length: rows * 3 }, () => rng.normal()),
  y: Array.from({ length: rows }, () => rng.int(4)),
});

/** Real threads, serving the same task from their own copy of the library. */
const HELPER = `
  import { parentPort } from "node:worker_threads";
  import { crossEntropy, Linear, Random, serve, Tensor } from "${new URL("../src/index.ts", import.meta.url)}";
  parentPort.on("message", (port) => {
    const model = new Linear(3, 4, new Random(77));
    serve({
      parameters: model.parameters(),
      loss({ x, y }) {
        if (y[0] === -1) throw new Error("A shard that cannot be judged.");
        return crossEntropy(model.forward(new Tensor(Float32Array.from(x), [y.length, 3])), y);
      },
    }, port);
  });`;
const threads: Worker[] = [];
const hire = (count: number): Port[] =>
  threads.slice(0, count).map((thread) => {
    const { port1, port2 } = new MessageChannel();
    thread.postMessage(port2, [port2 as never]);
    return port1;
  });

beforeAll(() => {
  const source = new URL(`data:text/javascript,${encodeURIComponent(HELPER)}`);
  for (let i = 0; i < 3; i++) threads.push(new Worker(source));
});
afterAll(() => Promise.all(threads.map((t) => t.terminate())));

describe("a crew", () => {
  test("finds the gradient of the whole batch from its shards", async () => {
    const task = linear(new Random(1));
    const shards = Array.from({ length: 4 }, (_, i) => batch(new Random(i), 8));
    const crew = new Crew(task, hire(3));
    const loss = await crew.gradients(shards);
    const found = task.parameters.map((p) => p.grad!.data);
    crew.close();
    for (const p of task.parameters) p.grad = null;
    const whole = task.loss({ x: shards.flatMap((s) => s.x), y: shards.flatMap((s) => s.y) });
    whole.backward();
    expect(loss).toBeCloseTo(whole.item(), 6);
    task.parameters.forEach((p, i) => p.grad!.data.forEach((v, j) => expect(found[i]![j]).toBeCloseTo(v, 6)));
  });

  test("trains to the same weights, bit for bit, with any number of helpers", async () => {
    const train = async (helpers: number): Promise<number[][]> => {
      const rng = new Random(5);
      const task = linear(rng);
      const crew = new Crew(task, hire(helpers));
      const optimizer = new Adam(task.parameters, { lr: 0.05 });
      for (let step = 0; step < 20; step++) {
        await crew.gradients(Array.from({ length: 4 }, () => batch(rng, 4)));
        optimizer.step();
      }
      crew.close();
      return task.parameters.map((p) => [...p.data]);
    };
    const alone = await train(0);
    for (const helpers of [1, 2, 3]) expect(await train(helpers)).toEqual(alone);
  });

  test("passes on what went wrong in a helper", async () => {
    const crew = new Crew(linear(new Random(1)), hire(1));
    await expect(crew.gradients([{ x: [1, 2, 3], y: [-1] }, batch(new Random(1), 1)])).rejects.toThrow("cannot be judged");
    expect(await crew.gradients([batch(new Random(1), 2)])).toBeGreaterThan(0);
    crew.close();
  });

  test("takes one batch at a time", async () => {
    const crew = new Crew(linear(new Random(1)), hire(1));
    const first = crew.gradients([batch(new Random(1), 2)]);
    await expect(crew.gradients([batch(new Random(1), 2)])).rejects.toThrow("still busy");
    await first;
    await expect(crew.gradients([])).rejects.toThrow("no shards");
    crew.close();
  });
});
