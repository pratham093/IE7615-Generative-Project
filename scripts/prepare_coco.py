"""Build the curated COCO Captions subset (4,000 train + 1,000 eval images at 512x512).

    python scripts/prepare_coco.py --out work/coco_t2i --cache work/coco_cache
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i import config as C
from t2i.coco import build_dataset
from t2i.utils import get_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="work/coco_t2i")
    p.add_argument("--cache", default="work/coco_cache")
    p.add_argument("--train", type=int, default=C.SPLITS["train"][1])
    p.add_argument("--eval", type=int, default=C.SPLITS["eval"][1])
    p.add_argument("--seed", type=int, default=C.SEED)
    args = p.parse_args()

    splits = {"train": ("train2017", args.train), "eval": ("val2017", args.eval)}
    stats = build_dataset(args.out, args.cache, splits=splits, seed=args.seed, device=get_device())
    print(json.dumps({s: v["selected_images"] for s, v in stats["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
