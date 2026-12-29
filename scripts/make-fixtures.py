"""Records what PyTorch computes, so that the tests can hold chainrule to it without needing PyTorch.

    pip install torch
    python scripts/make-fixtures.py
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)


def dump(t):
    return {"shape": list(t.shape), "data": [round(v, 12) for v in t.detach().flatten().tolist()]}


def leaf(*shape, scale=1.0):
    return (torch.randn(*shape) * scale).requires_grad_()


def convolution():
    """PyTorch puts channels first. Only the layout differs, so permute on the way in and out."""
    x, w = leaf(2, 7, 6, 3), leaf(3, 3, 3, 4)
    b = leaf(4)
    y = F.conv2d(x.permute(0, 3, 1, 2), w.permute(3, 2, 0, 1), b, stride=2, padding=1)
    y = F.max_pool2d(torch.relu(y), 2)
    y = y.permute(0, 2, 3, 1)
    loss = F.cross_entropy(y.reshape(2, -1), torch.tensor([1, 3]))
    loss.backward()
    return {
        "inputs": {"x": dump(x), "w": dump(w), "b": dump(b)},
        "loss": loss.item(),
        "grads": {"x": dump(x.grad), "w": dump(w.grad), "b": dump(b.grad)},
    }


def transformer():
    """A whole two-layer GPT written against PyTorch's own building blocks, same weights, same batch."""
    vocabulary, context, width, heads, layers = 11, 6, 8, 2, 2
    p = {"tokens.weight": leaf(vocabulary, width, scale=0.3), "positions.weight": leaf(context, width, scale=0.3)}
    for i in range(layers):
        for norm in ("attentionNorm", "mlpNorm"):
            p[f"blocks.{i}.{norm}.gain"] = (1 + 0.1 * torch.randn(width)).requires_grad_()
            p[f"blocks.{i}.{norm}.bias"] = leaf(width, scale=0.1)
        for name, a, b in (
            ("attention.project", width, 3 * width),
            ("attention.output", width, width),
            ("expand", width, 4 * width),
            ("contract", 4 * width, width),
        ):
            p[f"blocks.{i}.{name}.weight"] = leaf(a, b, scale=0.3)
            p[f"blocks.{i}.{name}.bias"] = leaf(b, scale=0.1)
    p["norm.gain"] = (1 + 0.1 * torch.randn(width)).requires_grad_()
    p["norm.bias"] = leaf(width, scale=0.1)

    def linear(name, x):
        return F.linear(x, p[name + ".weight"].T, p[name + ".bias"])

    def norm(name, x):
        return F.layer_norm(x, (width,), p[name + ".gain"], p[name + ".bias"], eps=1e-5)

    ids = torch.randint(vocabulary, (3, context))
    targets = torch.randint(vocabulary, (3, context))
    x = p["tokens.weight"][ids] + p["positions.weight"]
    for i in range(layers):
        b = f"blocks.{i}."
        q, k, v = linear(b + "attention.project", norm(b + "attentionNorm", x)).split(width, dim=2)
        q, k, v = (t.view(3, context, heads, width // heads).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(3, context, width)
        x = x + linear(b + "attention.output", y)
        x = x + linear(b + "contract", F.gelu(linear(b + "expand", norm(b + "mlpNorm", x)), approximate="tanh"))
    logits = norm("norm", x) @ p["tokens.weight"].T
    loss = F.cross_entropy(logits.reshape(-1, vocabulary), targets.flatten())
    loss.backward()
    return {
        "config": {"vocabulary": vocabulary, "context": context, "width": width, "heads": heads, "layers": layers},
        "ids": ids.flatten().tolist(),
        "targets": targets.flatten().tolist(),
        "parameters": {k: dump(v) for k, v in p.items()},
        "loss": loss.item(),
        "grads": {k: dump(v.grad) for k, v in p.items()},
    }


def optimizers():
    """Where each optimizer ends up after 25 steps on the same curved problem."""
    start, target = torch.randn(3, 4), torch.randn(3, 4)
    makers = {
        "sgd": lambda p: torch.optim.SGD(p, lr=0.05),
        "momentum": lambda p: torch.optim.SGD(p, lr=0.02, momentum=0.9, weight_decay=0.01),
        "nesterov": lambda p: torch.optim.SGD(p, lr=0.02, momentum=0.9, nesterov=True),
        "rmsprop": lambda p: torch.optim.RMSprop(p, lr=0.02),
        "adam": lambda p: torch.optim.Adam(p, lr=0.05),
        "adamw": lambda p: torch.optim.AdamW(p, lr=0.05, weight_decay=0.1),
    }
    ends = {}
    for name, make in makers.items():
        w = start.clone().requires_grad_()
        optimizer = make([w])
        for _ in range(25):
            optimizer.zero_grad()
            (torch.sin(w) * w + (w - target) ** 2).sum().backward()
            optimizer.step()
        ends[name] = dump(w)
    return {"start": dump(start), "target": dump(target), "ends": ends}


fixtures = {
    "torch": torch.__version__.split("+")[0],
    "convolution": convolution(),
    "transformer": transformer(),
    "optimizers": optimizers(),
}
out = Path(__file__).parent.parent / "packages/chainrule/test/pytorch.fixture.json"
out.write_text(json.dumps(fixtures, separators=(",", ":")) + "\n")
assert math.isfinite(fixtures["transformer"]["loss"])
print(f"Wrote {out.stat().st_size // 1024} KB")
