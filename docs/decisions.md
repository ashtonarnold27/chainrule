# Decisions

Each one with its reason and its price.

## Gradient rules are built from the operations themselves

The usual shortcut is to write each backward step as a raw loop. It is quicker to run, but it is a dead end:
the result has no graph, so it cannot be differentiated again. Here every rule uses recorded operations. That
gives derivatives of any order, and each rule is short enough to check by eye.

*Price:* more small arrays in the backward pass than hand-fused loops would need.

## Dense arrays, no strided views

PyTorch can transpose or slice without copying, by changing how it steps through memory. Then every
operation has to cope with every layout. Here values always lie in order, only the operations that move data
think about strides, and everything else is a single loop. The one place where views would matter most,
transposed matrix products, is covered by flags on the kernel.

*Price:* `slice` and `permute` copy.

## Copy in, compute, copy out

Tensors live in ordinary JavaScript arrays. The WebAssembly side has one scratch area that every call reuses.
Keeping tensors in WebAssembly memory would save the copies, but JavaScript cannot tell when a tensor dies
there, so users would have to free them by hand. For a product of n x n matrices the copy costs n² and the
work n³, so it hardly shows. Below about 2,000 multiplications the plain loop runs instead.

*Price:* cheap operations such as `add` gain nothing from WebAssembly, so they stay in JavaScript.

## WebAssembly rather than the graphics card

A graphics card wins on large models. These are small, with hundreds of short operations per step, and a good
part of the gain would go into starting them and reading back results for every frame. WebAssembly SIMD works in
every current browser, multiplies matrices to the same last digit on every processor, and can be tested without a graphics card.

*Price:* a ceiling on size. A few hundred thousand weights is comfortable, millions are not.

## No fused multiply-add

Relaxed SIMD could nearly double the matrix kernel's peak speed, but it lets each processor round differently.
Then the same seed would train a different network on another processor, and tests could only compare roughly.

One gap is left: `Math.exp` and its relatives may differ in the last digit between browsers, so the same seed is only sure
to repeat itself in the same browser.

## Channels last

Images are stored as height, width, channels. A window's rows are then unbroken stretches of memory, and the
matrix product's output is already in the right order. PyTorch puts channels first by default, so the
comparison tests rearrange on the way in and out.

## 64-bit numbers exist only to check 32-bit ones

Training uses 32 bits. But a gradient measured by nudging inputs has only two or three good digits in 32 bits,
which hides real mistakes. In 64 bits it has nine. Every operation accepts both.

This paid for itself. The rule for the second derivative of `gelu` used $x$ where it needed $x^2$. Training never
uses that rule, so nothing would have looked wrong. The second-derivative check failed at once.

## Memory reuse was tried and dropped

Profiling suggested that a transformer step loses time to fresh arrays, so a pool was built to reuse them. The
step went from 67 to 65 ms, and the pool added a rule that users could break: nothing made inside a step may be
kept. That was not worth 4%. The profile's other suspect, one-at-a-time `exp` and `tanh`, gave 20%.

## The compiled kernels are in the repository

Anyone can then run the project with Node alone. The risk is that the file and its source drift apart, so
continuous integration rebuilds it with the same compiler version and compares.

## The same shards on any number of threads

The obvious way to use n cores is to cut the batch into n pieces. Then a laptop and a phone would train slightly
different networks from the same seed, and a failing test on one could pass on the other. Always cutting into four
costs a little on fewer cores, and makes the result independent of the number of cores. The tests compare the weights bit for bit.

Weights and gradients are sent as messages. Shared memory would avoid copying half a megabyte per step, but browsers
allow it only on pages served with special headers, which GitHub Pages cannot send.

*Price:* on a single core, four small shards take longer than one large batch: 219 ms instead of 204 for the benchmark's
transformer.

## Trained networks are ordinary safetensors files

A format of our own would have been ten lines shorter. But a file that only its own program can read proves little,
and safetensors is simple enough: a JSON header, then the numbers. Continuous integration opens the shipped files
with Python's library, so the claim is checked by somebody else's code.

Rounding to 8 bits happens per row, not per matrix. One large weight then costs precision only in its own row.
Nothing is computed in 8 bits: the numbers are widened again on loading, so this saves download time and not
arithmetic.

*Price:* a loaded network can be used but not trained on as if nothing had happened, because the optimizer's
running averages are not stored. They would take several times the space of the weights.

## The generative model predicts the picture

Flow matching is usually taught with a network that outputs the direction. Turned into each other they are the same
thing on paper. In a narrow network they are not: a direction contains all of the noise, which has no structure to
compress. [The experiment](experiments.md) shows how much that matters.

## Colour means sign

One scale is used for weights, activations, gradients and answers: warm above zero, cool below, the page's own
colour at zero. The two were chosen by measuring that they stay distinct for colour-blind viewers. The
exceptions are the optimizer race, where colour has to say who is who, and the sum on the Addition lab's circles.
