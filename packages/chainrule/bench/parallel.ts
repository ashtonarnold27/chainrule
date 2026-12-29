// How much do more threads help? Run with `npm run bench:parallel`.
import { isMainThread, parentPort, Worker } from "node:worker_threads";
import { availableParallelism } from "node:os";
import { Adam, Crew, crossEntropy, Random, serve, Transformer, type Task } from "../src/index.ts";

const [CONTEXT, ROWS, SHARDS] = [64, 16, 4];

function task(): Task<Int32Array> {
  const gpt = new Transformer({ vocabulary: 65, context: CONTEXT, width: 96, heads: 4, layers: 3 }, new Random(1));
  return { parameters: gpt.parameters(), loss: (ids) => crossEntropy(gpt.logits(ids, ids.length / CONTEXT), ids) };
}

if (isMainThread) {
  const mine = task();
  const rng = new Random(2);
  const shards = Array.from({ length: SHARDS }, () => Int32Array.from({ length: (ROWS / SHARDS) * CONTEXT }, () => rng.int(65)));
  let alone = 0;
  for (let helpers = 0; helpers < Math.min(SHARDS, availableParallelism()); helpers++) {
    const threads = Array.from({ length: helpers }, () => new Worker(new URL(import.meta.url)));
    const crew = new Crew(mine, threads.map((thread) => {
      const { port1, port2 } = new MessageChannel();
      thread.postMessage(port2, [port2 as never]);
      return port1;
    }));
    const optimizer = new Adam(mine.parameters, { lr: 1e-3 });
    const times: number[] = [];
    for (let i = 0; i < 40; i++) {
      const start = performance.now();
      await crew.gradients(shards);
      optimizer.step();
      if (i >= 10) times.push(performance.now() - start);
    }
    crew.close();
    await Promise.all(threads.map((t) => t.terminate()));
    const ms = times.toSorted((a, b) => a - b)[times.length >> 1]!;
    alone ||= ms;
    console.log(`${helpers + 1} thread${helpers ? "s" : " "}  ${ms.toFixed(0).padStart(4)} ms a step  ${(alone / ms).toFixed(1)}x`);
  }
} else {
  parentPort!.on("message", (port: MessagePort) => serve(task(), port));
}
