// Trains the networks behind "Skip to trained", and shows what rounding them to 8 bits costs.
//   node scripts/train-networks.ts          all of them, in a few minutes
//   node scripts/train-networks.ts text     one
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { digits } from "../experiments/digits.ts";
import type { Session } from "../apps/playground/src/engine/protocol.ts";
import { AdditionSession } from "../apps/playground/src/labs/addition/session.ts";
import { DigitsSession } from "../apps/playground/src/labs/digits/session.ts";
import { HandwritingSession } from "../apps/playground/src/labs/handwriting/session.ts";
import { LookupSession } from "../apps/playground/src/labs/lookup/session.ts";
import { TextSession } from "../apps/playground/src/labs/text/session.ts";

const data = new URL("../apps/playground/public/data/", import.meta.url);

/** The same configurations as in the labs, and one number that says how good a network is. */
const labs: Record<string, { open(): Session<any, any>; score(session: any): string }> = {
  digits: {
    open: () => new DigitsSession({ data: digits(), seed: 1, lr: 3e-3 }),
    score: (s: DigitsSession) => `${(s.frame().accuracy * 100).toFixed(1)}% right on unseen digits`,
  },
  handwriting: {
    open: () => new HandwritingSession({ data: digits(), seed: 1 }),
    score: (s: HandwritingSession) => `${s.frame().recognised} of 40 written digits read as asked`,
  },
  text: {
    open: () => new TextSession({ text: readFileSync(new URL("shakespeare.txt", data), "utf8"), seed: 1 }),
    score: (s: TextSession) => `surprise ${s.judge().toFixed(4)} on unseen text`,
  },
  addition: {
    open: () => new AdditionSession({ decay: 3, seed: 1 }),
    score: (s: AdditionSession) => `${(s.frame().right.unseen * 100).toFixed(1)}% right on unseen sums`,
  },
  lookup: {
    open: () => new LookupSession({ layers: 2, seed: 4 }),
    score: (s: LookupSession) => `surprise ${s.frame().surprise.toFixed(4)} on unseen rows`,
  },
};

const name = process.argv[2];
if (name) {
  const { open, score } = labs[name]!;
  const session = open();
  for (let i = 0; i < session.limit!; i++) await session.step();
  const [exact, small] = [session.save!(true), session.save!()];
  mkdirSync(new URL("trained/", data), { recursive: true });
  writeFileSync(new URL(`trained/${name}.safetensors`, data), small);
  for (const [what, file] of [["32 bits", exact], ["8 bits", small]] as const) {
    const copy = open();
    copy.load!(file);
    console.log(`${name.padEnd(12)} ${what.padEnd(8)} ${String(Math.round(file.length / 1024)).padStart(5)} KB   ${score(copy)}`);
  }
} else {
  await Promise.all(Object.keys(labs).map((lab) =>
    new Promise((resolve) => spawn(process.execPath, [fileURLToPath(import.meta.url), lab], { stdio: "inherit" }).once("exit", resolve))));
}
