"""Encode the eval prompts with the Stable Diffusion text encoder and cache them.

    python scripts/encode_text.py --data work/coco_t2i --out work/embeddings/eval_text.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.text import ClipTextEncoder, build_eval_cache
from t2i.utils import default_dtype, get_device, read_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="work/coco_t2i")
    p.add_argument("--out", default="work/embeddings/eval_text.pt")
    args = p.parse_args()

    rows = [r for r in read_jsonl(Path(args.data) / "metadata.jsonl") if r["split"] == "eval"]
    device = get_device()
    encoder = ClipTextEncoder(device=device, dtype=default_dtype(device))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cache = build_eval_cache([r["caption"] for r in rows], [r["image_id"] for r in rows], encoder, args.out)
    print(args.out, tuple(cache["clip_last"].shape))


if __name__ == "__main__":
    main()
