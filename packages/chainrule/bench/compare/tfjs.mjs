// The jobs of `npm run bench` that TensorFlow.js can do on its WebAssembly backend, on one thread.
//   npm install --no-save @tensorflow/tfjs@4.22 @tensorflow/tfjs-backend-wasm@4.22
//   node packages/chainrule/bench/compare/tfjs.mjs
import { createRequire } from "node:module";
import { dirname } from "node:path";

const require = createRequire(import.meta.url);
const tf = require("@tensorflow/tfjs");
const wasm = require("@tensorflow/tfjs-backend-wasm");
wasm.setWasmPaths(`${dirname(require.resolve("@tensorflow/tfjs-backend-wasm/package.json"))}/dist/`);
await tf.setBackend("wasm");
await tf.ready();
console.log(`TensorFlow.js ${tf.version.tfjs}, vector instructions: ${await tf.env().getAsync("WASM_HAS_SIMD_SUPPORT")}`);

function median(job, budget = 3000) {
  for (let i = 0; i < 3; i++) job();
  const samples = [];
  for (const end = performance.now() + budget; performance.now() < end; ) {
    const start = performance.now();
    job();
    samples.push(performance.now() - start);
  }
  return samples.toSorted((a, b) => a - b)[samples.length >> 1];
}

const weights = (shape, spread = 0.05) => tf.variable(tf.randomNormal(shape, 0, spread));
const step = (loss) => {
  const optimizer = tf.train.adam(1e-3);
  return () => {
    const value = optimizer.minimize(loss, true);
    value.dataSync();
    value.dispose();
  };
};
const oneHot = (n) => tf.oneHot(tf.tensor1d(Array.from({ length: n }, (_, i) => i % 10), "int32"), 10).toFloat();

for (const n of [64, 256]) {
  const [a, b] = [tf.randomNormal([n, n]), tf.randomNormal([n, n])];
  const ms = median(() => tf.tidy(() => tf.matMul(a, b).dataSync()));
  console.log(`matmul ${n}   ${((2 * n ** 3) / ms / 1e6).toFixed(1)} GFLOP/s`);
}

{
  const [w1, b1, w2, b2] = [weights([784, 256]), weights([256]), weights([256, 10]), weights([10])];
  const [x, y] = [tf.randomNormal([64, 784]), oneHot(64)];
  const loss = () => tf.losses.softmaxCrossEntropy(y, x.matMul(w1).add(b1).relu().matMul(w2).add(b2));
  console.log(`two dense layers, 64 images   ${median(step(loss)).toFixed(1)} ms`);
}

try {
  const [filters, bias, w, b] = [weights([3, 3, 1, 8]), weights([8]), weights([1568, 10]), weights([10])];
  const [x, y] = [tf.randomNormal([64, 28, 28, 1]), oneHot(64)];
  const loss = () =>
    tf.losses.softmaxCrossEntropy(y, tf.conv2d(x, filters, 1, "same").add(bias).relu().maxPool(2, 2, "valid").reshape([64, 1568]).matMul(w).add(b));
  console.log(`one convolution, 64 images   ${median(step(loss)).toFixed(1)} ms`);
} catch (error) {
  console.log(`one convolution: ${error.message.split("\n")[0]}`);
}
