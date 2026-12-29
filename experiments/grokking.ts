// What makes a network go from knowing sums by heart to adding? See docs/experiments.md.
import { AdditionSession, type Parts } from "../apps/playground/src/labs/addition/session.ts";
import { round, study } from "./pool.ts";

const configs = [0, 0.5, 1, 2, 3].flatMap((decay) => [1, 2, 3, 4, 5].map((seed) => ({ decay, seed })));

await study(import.meta.url, configs, async (config) => {
  const session = new AdditionSession(config);
  for (let i = 0; i < session.limit; i++) await session.step();
  const right = (parts: Parts): { seen: number; unseen: number } => {
    session.tell({ a: 0, b: 0, parts });
    const { seen, unseen } = session.frame().right;
    return { seen: round(seen), unseen: round(unseen) };
  };
  const { history, clocks } = session.frame();
  const curve = history.steps.map((step, i) => ({
    step, seen: round(history.series.seen![i]!, 1), unseen: round(history.series.unseen![i]!, 1),
  }));
  return {
    all: right("all"), clocks: right("clocks"), rest: right("rest"),
    shares: clocks.map((c) => ({ turns: c.turns, share: round(c.share) })), curve,
  };
});
