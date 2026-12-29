import type { DigitData } from "./session.ts";

/** Unpacks the sheet of 28 x 28 tiles, 100 to a row, into one image after another. */
export async function loadDigits(): Promise<DigitData> {
  const at = (file: string): URL => new URL(`data/${file}`, document.baseURI);
  const [answers, sheet] = await Promise.all([
    fetch(at("digits.json")).then((r) => r.json()) as Promise<{ train: number; test: number; labels: string }>,
    fetch(at("digits.png")).then((r) => r.blob()).then((b) => createImageBitmap(b)),
  ]);
  const { width, height } = sheet;
  const canvas = document.createElement("canvas");
  Object.assign(canvas, { width, height });
  const context = canvas.getContext("2d", { willReadFrequently: true })!;
  context.drawImage(sheet, 0, 0);
  const { data } = context.getImageData(0, 0, width, height);
  const perRow = width / 28;
  const pixels = new Uint8Array(width * height);
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i += 4) {
      const tile = Math.floor(y / 28) * perRow + Math.floor(x / 28);
      pixels[tile * 784 + (y % 28) * 28 + (x % 28)] = data[i]!;
    }
  }
  return { pixels, labels: Uint8Array.from(answers.labels, Number), train: answers.train, test: answers.test };
}

/**
 * Prepares a drawing the way MNIST's authors prepared theirs: scaled so the ink fits 20 x 20,
 * then centred by its weight. Without this, a small or off-centre digit looks like nothing the
 * network has seen.
 */
export function centre(ink: Float32Array, side: number): Float32Array {
  let [left, right, top, bottom] = [side, -1, side, -1];
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      if (ink[y * side + x]! < 0.1) continue;
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
    }
  }
  const out = new Float32Array(784);
  if (right < 0) return out;
  const scale = Math.max(right - left + 1, bottom - top + 1) / 20;
  // Average the ink over each target pixel, first centred by its box, then shifted by its weight.
  const average = (cx: number, cy: number): Float32Array => {
    const picture = new Float32Array(784);
    const samples = 4;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        let sum = 0;
        for (let s = 0; s < samples * samples; s++) {
          const sx = Math.floor(cx + (x + ((s % samples) + 0.5) / samples - 14) * scale);
          const sy = Math.floor(cy + (y + (Math.floor(s / samples) + 0.5) / samples - 14) * scale);
          if (sx >= 0 && sx < side && sy >= 0 && sy < side) sum += ink[sy * side + sx]!;
        }
        picture[y * 28 + x] = sum / samples ** 2;
      }
    }
    return picture;
  };
  const [cx, cy] = [(left + right + 1) / 2, (top + bottom + 1) / 2];
  const first = average(cx, cy);
  let [mass, mx, my] = [0, 0, 0];
  first.forEach((v, i) => {
    mass += v;
    mx += v * ((i % 28) + 0.5);
    my += v * (Math.floor(i / 28) + 0.5);
  });
  return average(cx + (mx / mass - 14) * scale, cy + (my / mass - 14) * scale);
}
