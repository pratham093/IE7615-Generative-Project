import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_dtype(device):
    return torch.float16 if device == "cuda" else torch.float32


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_pil(image):
    """[3,H,W] float tensor in [0,1] to a PIL image."""
    array = (image.permute(1, 2, 0).float().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(array)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
