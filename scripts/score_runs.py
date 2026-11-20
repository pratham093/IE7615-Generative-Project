"""Score every generated run that is complete: OpenCLIP ViT-H/14 CLIP score and KID against the 1,000 real eval images.

    python scripts/score_runs.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.metrics import ClipScore, InceptionFeatures, score_run
from t2i.paths import ensure_dataset, store_dir
from t2i.prompts import load_prompt_set
from t2i.runs import finished_ids


def main():
    store, data = store_dir(), ensure_dataset()
    inception = InceptionFeatures()
    real = inception.folder(data / "images" / "eval", store / "features" / "real_eval.npz")
    clip = ClipScore()
    for run in sorted((store / "gen").iterdir()):
        cfg_path = run / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        expected = len(load_prompt_set(store / "prompts", cfg["prompt_set"]))
        if len(finished_ids(run)) < expected:
            print(f"skip {run.name}: incomplete")
            continue
        r = score_run(run, clip, inception, real, store / "features")
        print(f"{run.name:20s} CLIP {r['clip_score']:.2f}  KIDx1000 {r['kid_x1000']:.2f}  flagged {r['nsfw_flagged']}")


if __name__ == "__main__":
    main()
