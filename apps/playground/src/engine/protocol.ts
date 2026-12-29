import type { Port } from "chainrule";

/** Batches are always cut into this many shards, so that a seed gives the same run on any number of cores. */
export const SHARDS = 4;

/** Finds helpers that can judge shards for a lab. `spec` is all they need to build the same model. */
export type Hire = (lab: string, spec: unknown) => Port[];
export const nobody: Hire = () => [];

/**
 * What a lab runs inside the worker. It knows nothing about threads or timing: something else
 * decides when to train and when to look.
 */
export interface Session<Frame = unknown, Command = unknown> {
  /** Trains on one batch, perhaps with help from other threads. */
  step(): void | Promise<void>;
  /** Everything the screen needs right now, as plain data. */
  frame(): Frame;
  /** Reacts to the person: a changed learning rate, a drawing, a prompt. */
  tell(command: Command): void;
  /** At most this many steps per second, so that small networks do not finish in a blink. */
  readonly pace?: number;
  /** Training stops by itself after this many steps. */
  readonly limit?: number;
}

export type ToWorker =
  | { type: "open"; id: number; lab: string; config: unknown }
  | { type: "run"; on: boolean }
  | { type: "step" }
  | { type: "tell"; command: unknown }
  | { type: "look" };

/**
 * `finished` says that the session reached its limit. A plain "is it running" would be ambiguous: a
 * frame sent just before a click on Train would say no, and look as if training had stopped.
 */
export type FromWorker =
  | { type: "frame"; id: number; frame: unknown; steps: number; rate: number; finished: boolean }
  | { type: "failed"; id: number; message: string };
