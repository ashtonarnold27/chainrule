"""The jobs as `npm run bench` in PyTorch on one thread.

pip install torch
python packages/chainrule/bench/compare/pytorch.py
"""
import time

import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(1)


def median_ms(job, budget=3.0):
    for _ in range(3):
        job()
    samples, end = [], time.perf_counter() + budget
    while time.perf_counter() < end:
        start = time.perf_counter()
        job()
        samples.append((time.perf_counter() - start) * 1e3)
    return sorted(samples)[len(samples) // 2]


def training_step(model, x, y):
    optimizer = torch.optim.Adam(model.parameters())

    def step():
        optimizer.zero_grad()
        F.cross_entropy(model(x).flatten(0, -2), y).backward()
        optimizer.step()

    return step


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.project, self.output = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.expand, self.contract = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.project(self.norm1(x)).view(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.output(mixed.transpose(1, 2).reshape(batch, length, width))
        return x + self.contract(F.gelu(self.expand(self.norm2(x)), approximate="tanh"))


class Transformer(nn.Module):
    def __init__(self, vocabulary=65, context=64, width=96, heads=4, layers=3):
        super().__init__()
        self.tokens, self.positions = nn.Embedding(vocabulary, width), nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)

    def forward(self, ids):
        x = self.blocks(self.tokens(ids) + self.positions.weight)
        return self.norm(x) @ self.tokens.weight.T


a, b = torch.randn(256, 256), torch.randn(256, 256)
print(f"matmul 256                 {2 * 256**3 / median_ms(lambda: a @ b) / 1e6:.0f} GFLOP/s")

dense = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
job = training_step(dense, torch.randn(64, 784), torch.randint(10, (64,)))
print(f"two dense layers, 64 images {median_ms(job):.2f} ms")

cnn = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(784, 10),
)  # fmt: skip
digits = training_step(cnn, torch.randn(64, 1, 28, 28), torch.randint(10, (64,)))
print(f"digit network, 64 images   {median_ms(digits):.1f} ms")

gpt = Transformer()
ids = torch.randint(65, (16, 64))
print(f"transformer, {sum(p.numel() for p in gpt.parameters())} weights {median_ms(training_step(gpt, ids, ids.flatten())):.1f} ms")
