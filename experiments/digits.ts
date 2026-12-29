import { readFileSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { halve } from "../apps/playground/src/labs/handwriting/session.ts";

const folder = new URL("../apps/playground/public/data/", import.meta.url);

/** The playground's digits as 14 x 14 pictures from -1 to 1, and their labels. Test digits come last. */
export function digits(): { pixels: Uint8Array; pictures: Float32Array; labels: Uint8Array; train: number; test: number } {
  const { train, test, labels } = JSON.parse(readFileSync(new URL("digits.json", folder), "utf8"));
  const { width, height, values } = grey(readFileSync(new URL("digits.png", folder)));
  const pixels = new Uint8Array(width * height);
  for (let i = 0; i < pixels.length; i++) {
    const [x, y] = [i % width, Math.floor(i / width)];
    pixels[(Math.floor(y / 28) * (width / 28) + Math.floor(x / 28)) * 784 + (y % 28) * 28 + (x % 28)] = values[i]!;
  }
  return { pixels, pictures: halve(pixels, train + test), labels: Uint8Array.from(labels as string, Number), train, test };
}

/** Reads the one kind of PNG that scripts/make-data.py writes: 16 colours from a table, two pixels a byte. */
function grey(file: Buffer): { width: number; height: number; values: Uint8Array } {
  const chunks: Record<string, Buffer[]> = {};
  for (let at = 8; at < file.length; ) {
    const length = file.readUInt32BE(at);
    (chunks[file.toString("latin1", at + 4, at + 8)] ??= []).push(file.subarray(at + 8, at + 8 + length));
    at += length + 12;
  }
  const [header, table] = [chunks.IHDR![0]!, chunks.PLTE![0]!];
  const [width, height] = [header.readUInt32BE(0), header.readUInt32BE(4)];
  if (header[8] !== 4 || header[9] !== 3) throw new Error("Expected a PNG with a table of 16 colours.");
  const data = inflateSync(Buffer.concat(chunks.IDAT!));
  const stride = Math.ceil(width / 2);
  const above = new Uint8Array(stride);
  const values = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const start = y * (stride + 1);
    const filter = data[start]!;
    let [left, corner] = [0, 0];
    for (let i = 0; i < stride; i++) {
      const up = above[i]!;
      const guess = [0, left, up, (left + up) >> 1, paeth(left, up, corner)][filter]!;
      left = (data[start + 1 + i]! + guess) & 255;
      corner = up;
      above[i] = left;
      values[y * width + 2 * i] = table[(left >> 4) * 3]!;
      if (2 * i + 1 < width) values[y * width + 2 * i + 1] = table[(left & 15) * 3]!;
    }
  }
  return { width, height, values };
}

function paeth(left: number, up: number, corner: number): number {
  const [a, b, c] = [Math.abs(up - corner), Math.abs(left - corner), Math.abs(left + up - 2 * corner)];
  return a <= b && a <= c ? left : b <= c ? up : corner;
}
