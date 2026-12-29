import { DigitsSession } from "../labs/digits/session.ts";
import { HandwritingSession } from "../labs/handwriting/session.ts";
import { ShapesSession } from "../labs/shapes/session.ts";
import { TextSession } from "../labs/text/session.ts";
import type { FromWorker, Session, ToWorker } from "./protocol.ts";

const labs: Record<string, (config: any) => Session<any, any>> = {
  shapes: (config) => new ShapesSession(config),
  digits: (config) => new DigitsSession(config),
  handwriting: (config) => new HandwritingSession(config),
  text: (config) => new TextSession(config),
};

let session: Session<any, any> | null = null;
let id = 0;
let running = false;
let looping = false;
let steps = 0;
/** The last second or so of progress, never empty: the pace and the rate are measured against it. */
let recent = [{ steps: 0, time: performance.now() }];
const mark = (): void => void (recent = [{ steps, time: performance.now() }]);

const post = (message: FromWorker): void => self.postMessage(message);

/** Milliseconds to train before letting messages in. */
const SLICE = 12;

// Posting to ourselves comes back after any waiting messages, and without setTimeout's delay.
const relay = new MessageChannel();
relay.port1.addEventListener("message", loop);
relay.port1.start();

function start(): void {
  if (looping || !running || !session) return;
  looping = true;
  loop();
}

function loop(): void {
  if (!running || !session) {
    looping = false;
    return;
  }
  guarded(() => {
    const began = performance.now();
    const pace = session!.pace ?? Infinity;
    const origin = recent[0]!;
    while (performance.now() - began < SLICE) {
      if (steps - origin.steps >= ((performance.now() - origin.time) / 1000) * pace) break;
      train();
      if (finished()) {
        running = false;
        break;
      }
    }
    recent.push({ steps, time: performance.now() });
    while (recent.length > 2 && recent.at(-1)!.time - recent[1]!.time > 1000) recent.shift();
  });
  if (session?.pace) setTimeout(loop, 4);
  else relay.port2.postMessage(null);
}

function train(): void {
  session!.step();
  steps++;
}

const finished = (): boolean => steps >= (session?.limit ?? Infinity);

function rate(): number {
  const [first, last] = [recent[0]!, recent.at(-1)!];
  if (!running || last.time === first.time) return 0;
  return ((last.steps - first.steps) * 1000) / (last.time - first.time);
}

/** An error in a session reaches the page instead of dying silently in the worker. */
function guarded(work: () => void): void {
  try {
    work();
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
        session = labs[data.lab]!(data.config);
        break;
      case "run":
        // Counting from now, or it would race to make up for the time spent paused.
        if (!running) mark();
        running = data.on;
        start();
        break;
      case "step":
        if (session) train();
        break;
      case "tell":
        session?.tell(data.command);
        break;
      case "look":
        // The page asks for each frame when it is ready to draw, so frames never queue up.
        if (session) post({ type: "frame", id, frame: session.frame(), steps, rate: rate(), finished: finished() });
        break;
    }
  }),
);
