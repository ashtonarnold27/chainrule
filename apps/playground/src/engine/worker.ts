import { AdditionSession } from "../labs/addition/session.ts";
import { DigitsSession } from "../labs/digits/session.ts";
import { HandwritingSession } from "../labs/handwriting/session.ts";
import { LookupSession } from "../labs/lookup/session.ts";
import { ShapesSession } from "../labs/shapes/session.ts";
import { TextSession } from "../labs/text/session.ts";
import type { Job } from "./helper.ts";
import { SHARDS, type FromWorker, type Hire, type Session, type ToWorker } from "./protocol.ts";

const labs: Record<string, (config: any, hire: Hire) => Session<any, any>> = {
  shapes: (config) => new ShapesSession(config),
  digits: (config, hire) => new DigitsSession(config, hire),
  handwriting: (config, hire) => new HandwritingSession(config, hire),
  lookup: (config, hire) => new LookupSession(config, hire),
  addition: (config, hire) => new AdditionSession(config, hire),
  text: (config, hire) => new TextSession(config, hire),
};

/** Threads that lend a hand, kept for the next network. With this one, there is one for every shard. */
const helpers: Worker[] = [];
let alone = typeof Worker === "undefined"; // Older versions of Safari have no workers inside workers.
let ports: MessagePort[] = [];
/** Ports of networks that were replaced. A step of theirs may still be waiting for answers. */
let retired: MessagePort[] = [];
const dismiss = (): void => {
  for (const port of retired) port.close();
  retired = [];
};
const hire: Hire = (lab, spec) => {
  const wanted = alone ? 0 : Math.min(SHARDS, navigator.hardwareConcurrency || 1) - 1;
  while (helpers.length < wanted) {
    const helper = new Worker(new URL("./helper.ts", import.meta.url), { type: "module" });
    helper.addEventListener("error", abandoned);
    helpers.push(helper);
  }
  ports = helpers.map((helper) => {
    const { port1, port2 } = new MessageChannel();
    helper.postMessage({ lab, spec, port: port2 } satisfies Job, [port2]);
    return port1;
  });
  return ports;
};

/** How the current network was asked for, and everything said to it before its first step. */
let opened: { lab: string; config: unknown; trained?: ArrayBuffer | undefined; from: number; told: unknown[] } | null = null;

/** A helper that could not start never answers, so the first step never ends. Begin again without any. */
function abandoned(): void {
  if (alone || !opened) return;
  alone = true;
  for (const helper of helpers.splice(0)) helper.terminate();
  retired.push(...ports.splice(0));
  dismiss();
  looping = stepping = false;
  void guarded(() => {
    build();
    for (const command of opened!.told) session!.tell(command);
    return loop();
  });
}

function build(): void {
  const { lab, config, trained } = opened!;
  session = labs[lab]!(config, hire);
  if (trained) opened!.from = steps = session.load!(new Uint8Array(trained));
}

let session: Session<any, any> | null = null;
let id = 0;
let running = false;
let looping = false;
let stepping = false;
let steps = 0;
/** The last second or so of progress, never empty: the pace and the rate are measured against it. */
let recent = [{ steps: 0, time: performance.now() }];
const mark = (): void => void (recent = [{ steps, time: performance.now() }]);

const post = (message: FromWorker): void => self.postMessage(message);

/** Milliseconds to train before letting messages in. */
const SLICE = 12;

// Posting to ourselves comes back after any waiting messages, and without setTimeout's delay.
const relay = new MessageChannel();
relay.port1.start();
const breathe = (): Promise<unknown> =>
  new Promise((resolve) => {
    if (session?.pace) setTimeout(resolve, 4);
    else {
      relay.port1.addEventListener("message", resolve, { once: true });
      relay.port2.postMessage(null);
    }
  });

async function loop(): Promise<void> {
  if (looping) return;
  looping = true;
  for (;;) {
    if (!running || !session) break;
    await guarded(slice);
    await breathe();
  }
  looping = false;
}

async function slice(): Promise<void> {
  const began = performance.now();
  while (running && performance.now() - began < SLICE) {
    // Looked up every time, because the network may have been replaced during a step.
    const pace = session?.pace ?? Infinity;
    const origin = recent[0]!;
    if (steps - origin.steps >= ((performance.now() - origin.time) / 1000) * pace) break;
    await train();
    if (finished()) running = false;
  }
  recent.push({ steps, time: performance.now() });
  while (recent.length > 2 && recent.at(-1)!.time - recent[1]!.time > 1000) recent.shift();
}

async function train(): Promise<void> {
  const current = session;
  // While helpers are busy, messages come in. A second step has to wait, and the network may be replaced.
  if (!current || stepping) return;
  stepping = true;
  try {
    await current.step();
    if (session === current) steps++;
  } catch (error) {
    if (session === current) throw error;
  } finally {
    stepping = false;
    dismiss();
  }
}

const finished = (): boolean => steps >= (session?.limit ?? Infinity);

function rate(): number {
  const [first, last] = [recent[0]!, recent.at(-1)!];
  if (!running || last.time === first.time) return 0;
  return ((last.steps - first.steps) * 1000) / (last.time - first.time);
}

/** An error in a session reaches the page instead of dying silently in the worker. */
async function guarded(work: () => void | Promise<void>): Promise<void> {
  try {
    await work();
  } catch (error) {
    running = false;
    post({ type: "failed", id, message: error instanceof Error ? error.message : String(error) });
  }
}

self.addEventListener("message", ({ data }: MessageEvent<ToWorker>) =>
  guarded(() => {
    switch (data.type) {
      case "open":
        id = data.id;
        steps = 0;
        mark();
        session = null;
        retired.push(...ports);
        ports = [];
        if (!stepping) dismiss();
        opened = { lab: data.lab, config: data.config, trained: data.trained, from: 0, told: [] };
        build();
        break;
      case "run":
        // Counting from now, or it would race to make up for the time spent paused.
        if (!running) mark();
        running = data.on;
        void loop();
        break;
      case "step":
        return train();
      case "tell":
        if (steps === opened?.from) opened.told.push(data.command);
        session?.tell(data.command);
        break;
      case "look":
        // The page asks for each frame when it is ready to draw, so frames never queue up.
        if (session) {
          const frame = session.frame();
          post({ type: "frame", id, frame, steps, rate: rate(), finished: finished(), busy: session.busy ?? false });
        }
        break;
    }
  }),
);
