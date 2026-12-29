// How fast is a training step? Run with `npm run bench`.
import {
  Activation, Adam, Conv2d, crossEntropy, Flatten, Linear, matmul, MaxPool2d, Random, Sequential, Transformer, useWasm,
} from "../src/index.ts";

/** Median milliseconds per call, after a warm-up. */
function time(fn: () => void, budget = 1500): number {
  for (let i = 0; i < 3; i++) fn();
  const samples: number[] = [];
  for (const end = performance.now() + budget; performance.now() < end; ) {
    const start = performance.now();
    fn();
    samples.push(performance.now() - start);
  }
  return samples.toSorted((a, b) => a - b)[samples.length >> 1]!;
}

const rng = new Random(1);

for (const n of [8, 16, 32, 64, 128, 256, 512]) {
  const [a, b] = [rng.normalTensor([n, n]), rng.normalTensor([n, n])];
  const rate = (wasm: boolean): string => {
    useWasm(wasm);
    return ((2 * n ** 3) / time(() => void matmul(a, b), 400) / 1e6).toFixed(1).padStart(6);
  };
  console.log(`matmul ${String(n).padStart(3)}  javascript ${rate(false)} GFLOP/s   wasm ${rate(true)} GFLOP/s`);
}

const cnn = new Sequential(
  new Conv2d(1, 8, 3, rng, { pad: 1 }), new Activation("relu"), new MaxPool2d(2),
  new Conv2d(8, 16, 3, rng, { pad: 1 }), new Activation("relu"), new MaxPool2d(2),
  new Flatten(), new Linear(784, 10, rng),
);
const images = rng.normalTensor([64, 28, 28, 1]);
const digits = Array.from({ length: 64 }, () => rng.int(10));
const cnnAdam = new Adam(cnn.parameters(), { lr: 1e-3 });

const gpt = new Transformer({ vocabulary: 65, context: 64, width: 96, heads: 4, layers: 3 }, rng);
const ids = Int32Array.from({ length: 16 * 64 }, () => rng.int(65));
const gptAdam = new Adam(gpt.parameters(), { lr: 1e-3 });

const steps: Record<string, () => void> = {
  "digit network, 64 images": () => {
    cnnAdam.zeroGrad();
    crossEntropy(cnn.forward(images), digits).backward();
    cnnAdam.step();
  },
  [`transformer, ${gpt.parameterCount()} weights, 1,024 tokens`]: () => {
    gptAdam.zeroGrad();
    crossEntropy(gpt.logits(ids, 16), ids).backward();
    gptAdam.step();
  },
};
for (const [name, step] of Object.entries(steps)) {
  const ms = (wasm: boolean): string => {
    useWasm(wasm);
    return time(step, 3000).toFixed(1).padStart(6);
  };
  console.log(`training step: ${name}   javascript ${ms(false)} ms   wasm ${ms(true)} ms`);
}
