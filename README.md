# Chainrule

A machine learning library written from scratch, and a playground where you can watch networks learn and
look inside them while they do. It all runs in the browser, with no server and no machine learning
dependencies.

![A network learning to separate two spirals](docs/images/shapes.gif)

Every tile above is one neuron, showing what it answers at each point of the square. Warm is positive, cool
is negative, and zero is the colour of the page, so an untrained network is nearly invisible and appears as
it learns.

## The playground

| Lab | What you can do |
| --- | --- |
| **Shapes** | Reshape a network while it learns to separate spirals, moons, rings or points you draw yourself. |
| **Digits** | Train a convolutional network to read, to about 95% within 20 seconds or so. Then draw a digit and follow it through the filters, or ask which ink decided. |
| **Text** | Watch a 107,000-weight GPT go from noise to something like Shakespeare, one character at a time, and see what each attention head looks at. Or paste your own text. |
| **Optimizers** | Race gradient descent, momentum, RMSProp, Adam and Newton's method down the same hill. |
| **Calculus** | Type a formula and step through the chain rule on its graph, down to exact second derivatives. |

![The digits lab](docs/images/digits.jpg)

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
- **Layers:** linear, convolution, pooling, layer norm, dropout, embedding, attention, and a whole GPT.
- **Optimizers:** SGD with momentum or Nesterov, RMSProp, Adam and AdamW, with clipping and a schedule.
- **Fast enough to be fun.** Heavy loops run in 10 KB of hand-vectorised WebAssembly, built from Rust.

## How do I know it is right?

- Every operation's gradient is compared with one **measured** by nudging the inputs, and then its **second
  derivative** is too.
- A convolution, a complete transformer and every optimizer are compared with recorded results from
  **PyTorch 2.16**, and agree to nine digits.
- Random tests hold the WebAssembly to plain loops **bit for bit** on matrices whose exact answer is known.
- What the playground says about its landscapes and datasets is tested as well, and every lab is driven in
  Chromium, Firefox and WebKit.

## Speed

Measured on a 4-core cloud machine with Node 22, on one thread. `npm run bench` repeats it on yours.

| | Plain JavaScript | WebAssembly |
| --- | ---: | ---: |
| 256 x 256 matrix product | 1.2 GFLOP/s | 30.4 GFLOP/s |
| Training step, digit network, 64 images | 131 ms | 35 ms |
| Training step, 348,000-weight transformer, 1,024 tokens | 2,578 ms | 228 ms |

The JavaScript side is the simple reference version, not a tuned one.

## Run it

You need Node 22 or later. Rust is only needed to change the kernels.

```sh
npm install
npm run dev        # the playground
npm test           # library and lab tests
npm run e2e        # browser tests, after npm run build
npm run kernels    # rebuild the WebAssembly
```

## How it works

[docs/how-it-works.md](docs/how-it-works.md) follows one training step through the code.
[docs/decisions.md](docs/decisions.md) gives the choices behind it, and what they cost.

## Limits

This is for learning and for small models, not a replacement for PyTorch. It uses one processor thread and no
graphics card. There is no batch norm or recurrent layer, and convolution kernels must be square.

## Credits

Code: [MIT](LICENSE). Digits: a subset of [MNIST](https://en.wikipedia.org/wiki/MNIST_database) by Yann LeCun,
Corinna Cortes and Christopher Burges, reduced to 16 greys, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Text: Shakespeare, by way of Andrej Karpathy's "tiny Shakespeare".
