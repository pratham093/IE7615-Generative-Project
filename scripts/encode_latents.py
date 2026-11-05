"""Encode every dataset image with the Stable Diffusion VAE and cache the latents per split.

    python scripts/encode_latents.py --data work/coco_t2i --out work/latents
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.diffusion import load_vae
from t2i.latents import build_latent_cache
from t2i.utils import default_dtype, get_device, read_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="work/coco_t2i")
    p.add_argument("--out", default="work/latents")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    meta = read_jsonl(Path(args.data) / "metadata.jsonl")
    device = get_device()
    vae = load_vae(device=device, dtype=default_dtype(device))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "eval"]:
        rows = [r for r in meta if r["split"] == split]
        cache = build_latent_cache(rows, args.data, vae, out / f"{split}_latents.pt", args.batch_size)
        print(split, tuple(cache["mean"].shape))


if __name__ == "__main__":
    main()
