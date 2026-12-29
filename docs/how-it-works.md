# How it works

One training step, followed through the code.

```
packages/kernels      Rust: matrix product, softmax, gelu. Compiled to WebAssembly.
packages/chainrule    The library. No dependencies.
  src/backend           Chooses WebAssembly or plain JavaScript
  src/ops               Operations, each with its gradient rule
  src/autograd.ts       Walks the graph backwards
  src/nn                Layers, attention, the transformer
  src/optim.ts          Turns gradients into steps
  src/parallel.ts       Shares a batch between threads
apps/playground       React. Trains in a worker, draws on the page.
  src/engine            The worker, and the messages to and from it
  src/labs/*            One folder per lab
experiments           Questions answered with the library, and their results
```

## 1. Forward: compute, and remember how

A `Tensor` is a flat array of numbers and a shape. When an operation touches a tensor that wants a gradient,
its result keeps a small note: which inputs it came from and, for each of them, one function. For `a * b` the
functions are "multiply by b" and "multiply by a".

Following those notes from the loss back to the weights gives a graph.

## 2. Backward: the chain rule

Call the loss $L$. For each value $v$ in the graph we want $\bar v = \partial L / \partial v$. If $v$ is used
in $y_1, y_2, \dots$ then

$$\bar v = \sum_i \left(\frac{\partial y_i}{\partial v}\right)^{\top} \bar y_i$$

So visit the graph in reverse order, and by the time we reach $v$ every $\bar y_i$ is finished. The note's
function computes one term of the sum. It is called a **vector-Jacobian product** (VJP), because it applies
$J^\top$ without ever building $J$, which for a layer of a small transformer would have billions of entries.

One walk gives the slope for every weight, at a cost of a few forward passes. Going the other way, from
inputs to outputs, would take one pass per weight. That is why training uses this direction.

Three rules worth knowing:

- **Matrix product.** For $C = AB$: $\bar A = \bar C B^\top$ and $\bar B = A^\top \bar C$. Both are matrix
  products again, so the same fast kernel does them. It reads transposed matrices directly.
- **Broadcasting.** Adding a bias of 64 numbers to a batch copies it many times, and one number that is used
  many times collects a sum. So the transpose of "copy" is "add up".
- **Moves.** Slice and pad, take and put, unfold and fold are pairs, each the other's transpose.

## 3. Derivatives of derivatives

The gradient functions are written with the library's own operations. With `createGraph: true` the backward
walk is recorded like any other computation, and can be differentiated again.

A Hessian-vector product uses this without building the Hessian: $Hv = \nabla(\nabla f \cdot v)$. The
optimizer lab gets its curvatures and its Newton steps from it.

## 4. Convolution is a matrix product

`unfold` writes every 3 x 3 window of the images as a row of a matrix. Multiplying by the filters, one per
column, applies all of them everywhere at once. The gradient follows from the two rules above, so there is no
separate convolution gradient to get wrong.

## 5. The fast part

Nearly all arithmetic happens in matrix products. A simple triple loop spends its time waiting for memory.
The kernel in `packages/kernels` cuts the matrices into blocks that fit in the processor's caches, copies each
block into exactly the order it will be read in, and multiplies 6 x 8 tiles whose 48 results never leave the
registers. That is 25 times faster than plain loops here.

`softmax` and `gelu` are there too, because they call `exp` and `tanh` for every element. Four at a time with
a polynomial is several times faster than one at a time through `Math`.

## 6. On several cores

The loss is an average over a batch, so its gradient is the average of the gradients of the batch's parts.
`Crew` cuts a batch into four shards, sends weights and shards to helper threads, and averages what comes back.
The optimizer runs in one place and cannot tell the difference.

Adding rounded numbers in another order gives another last digit, and after a thousand steps another network. So
the shards are always the same four, each is computed alone, and they are added in their own order, however many
threads there are.

## 7. Pictures out of noise

Take a real digit $x_1$ and pure noise $x_0$, and walk the straight line between them: $x_t = (1-t)\,x_0 + t\,x_1$.
The direction is $x_1 - x_0$ all the way. Given only $x_t$, $t$ and the label, the network has to guess where the
line ends. Many lines cross at each spot, so the best guess is their average.

To write something new, start at fresh noise and take small steps towards the guess, asking again after each one.
Early guesses are a blur. As the picture commits to one digit, they sharpen. In a single step the average is all
one gets, which the lab shows.

For one label in ten during training the label is hidden. So the network can also say where it would go if nobody had
asked for anything, and going a bit further in the direction that the label adds gives clearer digits
("classifier-free guidance").

## 8. Writing without rereading

No position in a GPT looks ahead, so what it computed for old characters stays true when a new one arrives.
`Memory` keeps each layer's keys and values, and the next character costs one row of work instead of a whole
page. When the context is full, places have to be numbered anew, so the last half is read again once.

## 9. On the page

Training runs in a Web Worker, so the page stays responsive. The page **asks** for a frame when it is about to
draw, and the worker answers between two training steps. If drawing is slow, fewer frames are asked for, and
none pile up. The answers are plain arrays: neurons' pictures, weights, attention, losses.

A lab's `Session` has three methods, `step`, `frame` and `tell`, and knows nothing about workers or time.
That makes it easy to test: the tests train the same sessions that the page shows.
