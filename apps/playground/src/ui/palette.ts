import { useSyncExternalStore } from "react";

/**
 * One rule for colour: it means sign. Positive is warm, negative is cool, and zero is the colour
 * of the page, so an untrained network is nearly invisible and appears as it learns.
 */
export interface Palette {
  ink: string;
  muted: string;
  line: string;
  surface: string;
  pos: string;
  neg: string;
  /** 511 opaque colours from -1 to 1, packed for writing straight into an image. */
  ramp: Uint32Array;
  /** The same for things without a sign, such as handwriting: from the page to full ink. */
  inkRamp: Uint32Array;
}

const HALF = 255;

type Rgb = [number, number, number];

function rgb(css: string): Rgb {
  // The build shortens #ffffff to #fff.
  const hex = css.length === 4 ? css.replaceAll(/[^#]/g, "$&$&") : css;
  const n = Number.parseInt(hex.slice(1), 16);
  return [n >> 16, (n >> 8) & 255, n & 255];
}

function read(): Palette {
  const style = getComputedStyle(document.documentElement);
  const get = (name: string): string => style.getPropertyValue(`--${name}`).trim();
  const [pos, neg, ink] = [rgb(get("pos")), rgb(get("neg")), rgb(get("ink"))];
  return {
    ink: get("ink"), muted: get("muted"), line: get("line"), surface: get("surface"),
    pos: get("pos"), neg: get("neg"),
    ramp: blend(rgb(get("zero")), pos, neg),
    inkRamp: blend(rgb(get("zero")), ink, ink),
  };
}

function blend(zero: Rgb, pos: Rgb, neg: Rgb): Uint32Array {
  const ramp = new Uint32Array(2 * HALF + 1);
  for (let i = 0; i < ramp.length; i++) {
    const t = Math.abs(i - HALF) / HALF;
    const pole = i > HALF ? pos : neg;
    const [r, g, b] = zero.map((z, c) => Math.round(z + (pole[c]! - z) * t)) as Rgb;
    ramp[i] = (255 << 24) | (b << 16) | (g << 8) | r;
  }
  return ramp;
}

let current: Palette | null = null;
const listeners = new Set<() => void>();
function refresh(): void {
  current = read();
  for (const listener of listeners) listener();
}
const system = matchMedia("(prefers-color-scheme: dark)");
system.addEventListener("change", refresh);
// Also catches a host page that sets the theme from outside.
const watcher = new MutationObserver(refresh);
watcher.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

export const usePalette = (): Palette =>
  useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => (current ??= read()),
  );

/** The packed colour of a value from -1 to 1. */
export const shade = (ramp: Uint32Array, value: number): number =>
  ramp[Math.round((Math.max(-1, Math.min(1, value)) + 1) * HALF)]!;

/** The same colour for CSS. */
export function shadeCss(ramp: Uint32Array, value: number): string {
  const c = shade(ramp, value);
  return `rgb(${c & 255} ${(c >> 8) & 255} ${(c >> 16) & 255})`;
}

export const isDark = (): boolean => {
  const chosen = document.documentElement.dataset.theme;
  return chosen ? chosen === "dark" : system.matches;
};
