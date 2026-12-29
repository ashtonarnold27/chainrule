import type { ActivationName } from "chainrule";
import { DATASETS, type DatasetName, type Points } from "./datasets.ts";
import type { ShapesConfig } from "./session.ts";

export type Source = DatasetName | "drawn";

export interface Settings {
  source: Source;
  noise: number;
  hidden: number[];
  activation: ActivationName;
  optimizer: ShapesConfig["optimizer"];
  /** An index into RATES. */
  rate: number;
  drawn: Points;
  /** Which random weights to start from. Some are luckier than others. */
  seed: number;
}

export const RATES = [0.0003, 0.001, 0.003, 0.01, 0.02, 0.03, 0.1, 0.3, 1];
export const MOST_LAYERS = 4;
export const MOST_NEURONS = 8;
/** More would make an address too long for some chat programs. */
const MOST_POINTS = 200;

export const START: Settings = {
  seed: 4,
  source: "spirals",
  noise: 0.02,
  hidden: [8, 8, 6],
  activation: "tanh",
  optimizer: "adam",
  rate: 4,
  drawn: {
    xy: Float32Array.of(-0.45, 0.35, -0.3, 0.5, -0.55, 0.15, 0.4, -0.3, 0.55, -0.1, 0.25, -0.5),
    label: Float32Array.of(1, 1, 1, 0, 0, 0),
  },
};

const SOURCES: readonly Source[] = [...DATASETS.map((d) => d.name), "drawn"];
const ACTIVATIONS: readonly ActivationName[] = ["tanh", "relu", "gelu", "linear"];
const OPTIMIZERS: readonly ShapesConfig["optimizer"][] = ["adam", "momentum", "sgd"];

/** Points as x, y and class, in hundredths: `-45.35.1_40.-30.0`. */
const encode = ({ xy, label }: Points): string =>
  Array.from(label.slice(0, MOST_POINTS), (l, i) => `${Math.round(xy[2 * i]! * 100)}.${Math.round(xy[2 * i + 1]! * 100)}.${l}`).join("_");

function decode(text: string): Points | null {
  const points = text.split("_").slice(0, MOST_POINTS).map((p) => /^(-?\d{1,3})\.(-?\d{1,3})\.([01])$/.exec(p));
  if (!points.every((p) => p !== null && Math.abs(Number(p[1])) <= 100 && Math.abs(Number(p[2])) <= 100)) return null;
  return {
    xy: Float32Array.from(points.flatMap((p) => [Number(p![1]) / 100, Number(p![2]) / 100])),
    label: Float32Array.from(points, (p) => Number(p![3])),
  };
}

/** Only what differs from the opening settings, so that short changes make short links. */
export function toLink(s: Settings): string {
  const out = new URLSearchParams();
  if (s.source !== START.source) out.set("points", s.source);
  if (s.source === "drawn") out.set("at", encode(s.drawn));
  if (s.noise !== START.noise) out.set("noise", String(s.noise));
  if (s.hidden.join("-") !== START.hidden.join("-")) out.set("layers", s.hidden.join("-"));
  if (s.activation !== START.activation) out.set("activation", s.activation);
  if (s.optimizer !== START.optimizer) out.set("optimizer", s.optimizer);
  if (s.rate !== START.rate) out.set("rate", String(RATES[s.rate]));
  if (s.seed !== START.seed) out.set("seed", String(s.seed));
  return out.toString();
}

/** Anybody can write a link, so whatever makes no sense falls back to the opening settings. */
export function fromLink(link: URLSearchParams): Settings {
  const pick = <T extends string>(name: string, options: readonly T[], otherwise: T): T =>
    options.find((o) => o === link.get(name)) ?? otherwise;
  const noise = Number(link.get("noise") ?? NaN);
  const layers = link.get("layers") ?? "";
  const seed = Number(link.get("seed"));
  const rate = RATES.indexOf(Number(link.get("rate")));
  return {
    source: pick("points", SOURCES, START.source),
    noise: noise >= 0 && noise <= 0.15 ? noise : START.noise,
    hidden: new RegExp(`^[1-${MOST_NEURONS}](-[1-${MOST_NEURONS}]){0,${MOST_LAYERS - 1}}$`).test(layers)
      ? layers.split("-").map(Number) : START.hidden,
    activation: pick("activation", ACTIVATIONS, START.activation),
    optimizer: pick("optimizer", OPTIMIZERS, START.optimizer),
    rate: rate < 0 ? START.rate : rate,
    seed: Number.isInteger(seed) && seed > 0 && seed < 1e6 ? seed : START.seed,
    drawn: decode(link.get("at") ?? "") ?? START.drawn,
  };
}
