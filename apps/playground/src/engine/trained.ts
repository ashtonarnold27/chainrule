import { dequantize, fromSafetensors, quantize, toSafetensors, type Module } from "chainrule";
import type { History } from "./history.ts";

/** A finished network as a file, with the story of how it was trained. */
export function pack(model: Module, steps: number, history: History, exact = false): Uint8Array<ArrayBuffer> {
  const state = model.state() as Parameters<typeof quantize>[0];
  const story = JSON.stringify(history.view(), (_, v) => (typeof v === "number" ? Number(v.toPrecision(4)) : v));
  return toSafetensors(exact ? state : quantize(state), { steps: String(steps), history: story });
}

/** Puts a packed network into `model` and its story into `history`. Returns how many steps it was trained for. */
export function unpack(file: Uint8Array, model: Module, history: History): number {
  const { tensors, notes } = fromSafetensors(file);
  model.loadState(dequantize(tensors));
  if (notes.history) history.restore(JSON.parse(notes.history));
  return Number(notes.steps);
}
