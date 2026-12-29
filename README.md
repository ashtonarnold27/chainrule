# Chainrule

A machine learning library written from scratch, and a playground where you can watch networks learn and
look inside them while they do. It all runs in the browser, with no server and no machine learning
dependencies.

**[Open the playground](https://ashtonarnold27.github.io/chainrule/)**

![A network learning to separate two spirals](docs/images/shapes.gif)

Every tile above is one neuron, showing what it answers at each point of the square. Warm is positive, cool
is negative, and zero is the colour of the page, so an untrained network is nearly invisible and appears as
it learns.

## The playground

| Lab | What you can do |
| --- | --- |
| **Shapes** | Reshape a network while it learns to separate spirals, moons, rings or points you draw yourself. |
| **Digits** | Train a convolutional network to read, to about 95% within 20 seconds or so. Then draw a digit and follow it through the filters, or ask which ink decided. |
| **Handwriting** | Ask for a number and watch it appear out of noise, written by a small generative model that you trained half a minute ago. |
| **Text** | Watch a 107,000-weight GPT go from noise to something like Shakespeare, one character at a time, and see what each attention head looks at. Or paste your own text. |
| **Lookup** | Catch a transformer discovering, within seconds, how to look up what came next last time. Remove attention heads to see which ones it needs. |
| **Addition** | Watch a network learn half of an addition table by heart, fail at the other half, and then suddenly find out how to add. See the circles it invents for that, and take them away. |
| **Optimizers** | Race gradient descent, momentum, RMSProp, Adam and Newton's method down the same hill. |
| **Calculus** | Type a formula and step through the chain rule on its graph, down to exact second derivatives. |

In a hurry? Digits, Handwriting, Text, Lookup and Addition have a button that skips to a network trained earlier.
The address of the Shapes and Calculus labs holds what you set up there, so copying it shares it.

![Six digits appearing out of noise, each above the most similar real digit](docs/images/handwriting.gif)

*After about a minute of training. The small digits are the most similar ones among the 8,000 it learned from.*

![The digits lab](docs/images/digits.jpg)

## Experiments

The library is also a place to ask questions. [docs/experiments.md](docs/experiments.md) has three, each run with
several seeds and repeatable with one command: how a two-layer transformer learns to look things up while a one-layer
one cannot, when learning sums by heart turns into knowing how to add, and why the handwriting model predicts the picture and not the direction towards it.

![The addition lab after training: the table of sums, and the circles that the network arranges the numbers in](docs/images/addition.jpg)

![The lookup lab, where each head of a small transformer can be inspected and removed](docs/images/lookup.jpg)

![Two-layer transformers learn to look up what came next, one-layer transformers do not](docs/images/induction.svg)

## The library

```ts
import { Adam, crossEntropy, Linear, Random, Sequential, Activation, tensor } from "chainrule";

const rng = new Random(1);
const model = new Sequential(new Linear(2, 16, rng), new Activation("tanh"), new Linear(16, 2, rng));
const optimizer = new Adam(model.parameters(), { lr: 0.01 });

const x = tensor([[0, 0], [0, 1], [1, 0], [1, 1]]);
for (let step = 0; step < 500; step++) {
  optimizer.zeroGrad();
  crossEntropy(model.forward(x), [0, 1, 1, 0]).backward();
  optimizer.step();
}
```

- **Tensors** with broadcasting, reductions, slicing and batched matrix products.
- **Automatic differentiation to any order.** Every gradient rule is made of the same operations it
  differentiates, so `grad` of `grad` simply works. `hvp` and `hessian` are a few lines on top.
- **Layers:** linear, convolution, pooling, layer norm, dropout, embedding, attention, a whole GPT, and a flow
  matching model that generates pictures.
- **Optimizers:** SGD with momentum or Nesterov, RMSProp, Adam and AdamW, with clipping and a schedule.
- **Several cores.** A batch can be shared between threads, with the same result, bit for bit, on any number.
- **Saving and loading** in the safetensors format, which PyTorch projects share weights in, with optional rounding to
  8 bits.
- **Fast enough to be fun.** Heavy loops run in 10 KB of hand-vectorised WebAssembly, built from Rust.

## How do I know it is right?

- Every operation's gradient is compared with one **measured** by nudging the inputs, and then its **second
  derivative** is too.
- A convolution, a complete transformer and every optimizer are compared with recorded results from
  **PyTorch 2.16**, and agree to nine digits.
- Random tests hold the WebAssembly to plain loops **bit for bit** on matrices whose exact answer is known.
- The generative model is compared with the exact formula for a bell curve, and text written with remembered
  attention with text written without it.
- What the playground says about its landscapes and datasets is tested as well, and every lab is driven in
  Chromium, Firefox and WebKit, by mouse and by touch.

## Speed

Measured on a 4-core cloud machine with Node 22, on one thread. `npm run bench` repeats it on yours.

| | Plain JavaScript | WebAssembly |
| --- | ---: | ---: |
| 256 x 256 matrix product | 1.2 GFLOP/s | 30.4 GFLOP/s |
| Training step, digit network, 64 images | 131 ms | 35 ms |
| Training step, 348,000-weight transformer, 1,024 tokens | 2,578 ms | 228 ms |

The JavaScript side is the simple reference version, not a tuned one. So here is the same machine and one thread with
other people's libraries (scripts in [bench/compare](packages/chainrule/bench/compare)):

| | TensorFlow.js 4.22, WebAssembly | Chainrule | PyTorch 2.16, native |
| --- | ---: | ---: | ---: |
| 256 x 256 matrix product | 3.1 GFLOP/s | 30 GFLOP/s | 174 GFLOP/s |
| Training step, two dense layers | 15.7 ms | 4.0 ms | 1.1 ms |
| Training step, digit network | cannot train convolutions | 34 ms | 6.7 ms |
| Training step, the transformer above | not tried | 211 ms | 40 ms |

PyTorch is about five times faster. It runs outside the browser, where this processor offers vectors four times as wide as
WebAssembly has. TensorFlow.js was measured in Node, and on a graphics card it is a different story.

Sharing that transformer step between threads takes it from 219 ms on one to 115 on two and 79 on four
(`npm run bench:parallel`). Remembering past attention takes writing 64 characters from 186 ms to 31.
In the playground the gain from threads is smaller, because the browser needs the processor too.

## Size

The networks behind "Skip to trained" are stored as 8-bit integers with one scale per row. `npm run networks` trains
them again and prints this table.

| | 32 bits | 8 bits | Measured with 32 bits | With 8 bits |
| --- | ---: | ---: | --- | --- |
| Digits | 38 KB | 15 KB | 97.6% of unseen digits right | 97.6% |
| Handwriting | 1,514 KB | 401 KB | 39 of 40 written digits read as asked | 39 of 40 |
| Text | 424 KB | 120 KB | surprise 1.6154 per unseen character | 1.6157 |
| Addition | 80 KB | 24 KB | 99.9% of sums never practised right | 100.0% |
| Lookup | 238 KB | 72 KB | surprise 0.0030 per looked-up letter | 0.0032 |

## Run it

You need Node 22 or later. Rust is only needed to change the kernels.

```sh
npm install
npm run dev        # the playground
npm test           # library and lab tests
npm run e2e        # browser tests, after npm run build
npm run networks   # retrain the networks that ship with the playground
npm run kernels    # rebuild the WebAssembly
```

## How it works

[docs/how-it-works.md](docs/how-it-works.md) follows one training step through the code.
[docs/decisions.md](docs/decisions.md) gives the choices behind it, and what they cost.

## Limits

This is for learning and for small models, not a replacement for PyTorch. It uses the processor, up to four
threads of it, and no graphics card. There is no batch norm or recurrent layer, and convolution kernels must be square.

## Credits

Code: [MIT](LICENSE). Digits: a subset of [MNIST](https://en.wikipedia.org/wiki/MNIST_database) by Yann LeCun,
Corinna Cortes and Christopher Burges, reduced to 16 greys, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Text: Shakespeare, by way of Andrej Karpathy's "tiny Shakespeare".
