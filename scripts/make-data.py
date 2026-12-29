"""Packs the two training sets that the playground ships with.

    pip install numpy pillow
    python scripts/make-data.py

MNIST (LeCun, Cortes and Burges, CC BY-SA 3.0): the first 8,000 training and 1,000 test digits, as one
sheet of 28x28 tiles, 100 to a row, in 16 greys. That is a third of a megabyte or so instead of seven.
Shakespeare (public domain): the opening of the "tiny Shakespeare" collection, cut after a full speech.
"""

import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

MNIST = "https://storage.googleapis.com/cvdf-datasets/mnist/"
SHAKESPEARE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = Path(__file__).parent.parent / "apps/playground/public/data"
TRAIN, TEST, PER_ROW = 8000, 1000, 100


def fetch(url):
    with urllib.request.urlopen(url) as response:
        return response.read()


def images(name, count):
    raw = gzip.decompress(fetch(MNIST + name))
    return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28)[:count]


def labels(name, count):
    return gzip.decompress(fetch(MNIST + name))[8 : 8 + count]


OUT.mkdir(parents=True, exist_ok=True)
tiles = np.concatenate([images("train-images-idx3-ubyte.gz", TRAIN), images("t10k-images-idx3-ubyte.gz", TEST)])
rows = len(tiles) // PER_ROW
sheet = tiles.reshape(rows, PER_ROW, 28, 28).swapaxes(1, 2).reshape(rows * 28, PER_ROW * 28)
grey = Image.fromarray(np.round(sheet / 17).astype(np.uint8), mode="P")
grey.putpalette([v for i in range(16) for v in (i * 17,) * 3])
grey.save(OUT / "digits.png", bits=4, optimize=True)
answers = labels("train-labels-idx1-ubyte.gz", TRAIN) + labels("t10k-labels-idx1-ubyte.gz", TEST)
(OUT / "digits.json").write_text(json.dumps({"train": TRAIN, "test": TEST, "labels": "".join(map(str, answers))}) + "\n")

text = fetch(SHAKESPEARE).decode()[:300_000]
(OUT / "shakespeare.txt").write_text(text[: text.rindex("\n\n")] + "\n")
for f in sorted(OUT.iterdir()):
    print(f.name, f.stat().st_size // 1024, "KB")
