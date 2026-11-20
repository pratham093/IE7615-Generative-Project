"""Train one variant (bert_adapter, clip_adapter or lora). Rerunning the same command resumes from the last checkpoint.

    python scripts/train.py --variant bert_adapter --micro-batch 4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.paths import ensure_dataset, store_dir
from t2i.prompts import SEED_OFFSET
from t2i.train import VARIANTS, TrainConfig, Trainer
from t2i.utils import read_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--steps", type=int, default=TrainConfig.steps)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--micro-batch", type=int, default=TrainConfig.micro_batch, help="lower it if the GPU runs out of memory")
    args = p.parse_args()

    store, data = store_dir(), ensure_dataset()
    cfg = TrainConfig(args.variant, steps=args.steps, batch_size=args.batch_size, micro_batch=args.micro_batch)
    eval_rows = [r for r in read_jsonl(data / "metadata.jsonl") if r["split"] == "eval"]
    prompts = [r["caption"] for r in eval_rows[:4]]
    trainer = Trainer(cfg, data, store / "latents", store / "train")
    print(trainer.train(prompts, [SEED_OFFSET + i for i in range(4)]))


if __name__ == "__main__":
    main()
