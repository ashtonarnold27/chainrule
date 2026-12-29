"""Reads the shipped networks with Python's own safetensors library, to show that the files are what they claim.

pip install safetensors numpy
python scripts/check-safetensors.py
"""
from pathlib import Path

from safetensors import safe_open

for path in sorted((Path(__file__).parent.parent / "apps/playground/public/data/trained").glob("*.safetensors")):
    with safe_open(path, framework="numpy") as file:
        names = list(file.keys())
        weights = sum(file.get_tensor(name).size for name in names if not name.endswith(".scale"))
        print(f"{path.stem:12} {len(names):3} tensors  {weights:9,} weights  {file.metadata()['steps']} steps")
