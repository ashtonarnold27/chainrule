import { useCallback, useEffect, useRef, useState } from "react";
import type { FromWorker, ToWorker } from "./protocol.ts";

export interface Lab<Frame, Command> {
  frame: Frame | null;
  steps: number;
  /** Steps per second. */
  rate: number;
  running: boolean;
  error: string | null;
  run(on: boolean): void;
  step(): void;
  tell(command: Command): void;
  /** Starts over with fresh weights. */
  reset(): void;
  /** Starts over with a network that was trained before and comes with the page. */
  skip(): Promise<void>;
}

/** The worker, and what the page knows about it between messages. */
class Trainer {
  readonly #worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  #id = 0;
  #waiting = false;
  #stale = false;
  #timer = 0;
  running = false;

  constructor(hear: (message: FromWorker) => void) {
    this.#worker.addEventListener("message", ({ data }: MessageEvent<FromWorker>) => {
      this.#waiting = false;
      // Frames of a network that has since been replaced are dropped.
      if (data.id !== this.#id) return;
      if (data.type === "frame" && data.busy) this.#stale = true;
      hear(data);
    });
    this.#worker.addEventListener("error", (e) =>
      hear({ type: "failed", id: this.#id, message: e.message || "The training worker could not start." }),
    );
    const tick = (): void => {
      if (this.#id > 0 && !this.#waiting && (this.running || this.#stale)) {
        this.#waiting = true;
        this.#stale = false;
        this.#send({ type: "look" });
      }
      this.#timer = requestAnimationFrame(tick);
    };
    this.#timer = requestAnimationFrame(tick);
  }

  #send(message: ToWorker): void {
    this.#worker.postMessage(message);
  }
  /** Sends something that changes what there is to see. */
  touch(message: ToWorker): void {
    this.#send(message);
    this.#stale = true;
  }
  open(lab: string, config: unknown, trained?: ArrayBuffer): void {
    this.touch({ type: "open", id: ++this.#id, lab, config, trained });
    this.#send({ type: "run", on: this.running });
  }
  run(on: boolean): void {
    this.running = on;
    this.touch({ type: "run", on });
  }
  close(): void {
    cancelAnimationFrame(this.#timer);
    this.#worker.terminate();
  }
}

/**
 * Trains in a worker and hands the latest state to React, at most once per screen refresh. A new
 * `config` object starts a new network; null waits (for data to load, say).
 */
export function useLab<Frame, Command, Config>(
  lab: string,
  config: Config | null,
  autoplay = false,
): Lab<Frame, Command> {
  const [view, setView] = useState<{ frame: Frame | null; steps: number; rate: number }>({
    frame: null,
    steps: 0,
    rate: 0,
  });
  const [running, setRunning] = useState(autoplay);
  const [error, setError] = useState<string | null>(null);
  const trainer = useRef<Trainer | null>(null);
  // Remembered outside the trainer, because React's strict mode makes a second one.
  const wanted = useRef(autoplay);

  useEffect(() => {
    const t = new Trainer((message) => {
      if (message.type === "failed") {
        setError(`Training stopped: ${message.message}`);
        wanted.current = t.running = false;
        setRunning(false);
        return;
      }
      setView({ frame: message.frame as Frame, steps: message.steps, rate: message.rate });
      if (t.running && message.finished) {
        wanted.current = t.running = false;
        setRunning(false);
      }
    });
    t.running = wanted.current;
    trainer.current = t;
    return () => t.close();
  }, []);

  // Counts the networks asked for, so that a slow download does not replace a newer one.
  const asked = useRef(0);
  const reset = useCallback(() => {
    asked.current++;
    if (config === null) return;
    setError(null);
    trainer.current?.open(lab, config);
  }, [lab, config]);
  useEffect(reset, [reset]);

  const run = useCallback((on: boolean) => {
    wanted.current = on;
    setRunning(on);
    trainer.current?.run(on);
  }, []);
  const skip = useCallback(async () => {
    if (config === null) return;
    setError(null);
    run(false);
    const ask = ++asked.current;
    try {
      const response = await fetch(new URL(`data/trained/${lab}.safetensors`, document.baseURI));
      if (!response.ok) throw new Error(String(response.status));
      const trained = await response.arrayBuffer();
      if (ask === asked.current) trainer.current?.open(lab, config, trained);
    } catch {
      if (ask !== asked.current) return;
      setError("The trained network could not be loaded. Check your connection and try again.");
    }
  }, [lab, config, run]);
  const step = useCallback(() => trainer.current?.touch({ type: "step" }), []);
  const tell = useCallback((command: Command) => trainer.current?.touch({ type: "tell", command }), []);
  return { ...view, running, error, run, step, tell, reset, skip };
}
