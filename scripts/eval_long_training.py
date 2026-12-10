"""Generate and score the milestone weights of a long training run on the 1,000 eval prompts and the 50 novel prompts,
with the same prompts, seeds and metrics as Milestone 3.

    python scripts/eval_long_training.py --ref REF_DIR --steps 10000 20000 30000 40000

REF_DIR holds the Milestone 3 references: real_eval1000.npz, real_references.json, baseline_1000.json and .npz,
<variant>_1000.json and .npz (the 4,000-step run) and novel_prompts.json. Results go to <store>/results/long.json.
"""
import argparse
import gc
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.conditioning import ModelBank
from t2i.evaluate import (FrechetReference, InceptionPass, ObjectDetector, inception_score, object_recall,
                          paired_delta, precision_recall)
from t2i.metrics import ClipScore, kid, mean_ci
from t2i.paths import store_dir
from t2i.prompts import load_prompt_set
from t2i.runs import finished_ids, generate_run, run_config


def mean_diff(a, b):
    d, ci = paired_delta(lambda x, i: x[i].mean(), np.asarray(a, float), np.asarray(b, float))
    return [d, list(ci)]


def recall_diff(a, b):
    keep = [k for k, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None]
    return mean_diff([a[k] for k in keep], [b[k] for k in keep])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--variant", default="bert_adapter")
    p.add_argument("--steps", type=int, nargs="+", required=True)
    args = p.parse_args()

    store, ref_dir = store_dir(), Path(args.ref)
    gen_root, feats_dir = store / "gen", store / "features"
    out_path = store / "results" / "long.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompts = {s: load_prompt_set(store / "prompts", s) for s in ("eval1000", "novel50")}
    ids = {s: [q["image_id"] for q in prompts[s]] for s in prompts}

    for step in args.steps:
        tag = f"{args.variant}_{step // 1000}k"
        mstore = store / "milestones" / tag
        weights = mstore / "train" / args.variant / "final.pt"
        if not weights.exists():
            weights.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(store / "train" / args.variant / f"weights_{step}.pt", weights)
        changes = {"unet": "lora"} if args.variant == "lora" else {"embedding": args.variant}
        cfgs = [run_config(f"{tag}_{s}", "long", prompt_set=s, **changes) for s in prompts]
        if all(len(finished_ids(gen_root / c["name"])) == len(prompts[c["prompt_set"]]) for c in cfgs):
            continue
        bank = ModelBank(mstore, device="cuda")
        for cfg in cfgs:
            generate_run(cfg, prompts[cfg["prompt_set"]], bank, gen_root, batch_size=8)
        del bank
        gc.collect()
        torch.cuda.empty_cache()

    ref = json.loads((ref_dir / "real_references.json").read_text())
    real = np.load(ref_dir / "real_eval1000.npz")["features"]
    fid_ref = FrechetReference(real)
    old_name = f"{args.variant}_1000"
    runs = {n: json.loads((ref_dir / f"{n}.json").read_text()) for n in ("baseline_1000", old_name)}
    run_feats = {n: np.load(ref_dir / f"{n}.npz")["features"] for n in runs}
    for n, r in runs.items():
        assert r["image_ids"] == ids["eval1000"], f"{n} is not on the same prompts"
    novel_ref = json.loads((ref_dir / "novel_prompts.json").read_text())
    assert len(ref["targets"]) == len(ids["eval1000"])

    inception, clip, detector = InceptionPass("cuda"), ClipScore("cuda"), ObjectDetector("cuda")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for step in args.steps:
        tag = f"{args.variant}_{step // 1000}k"
        if tag in results:
            continue
        files = [gen_root / f"{tag}_eval1000" / f"{i:012d}.jpg" for i in ids["eval1000"]]
        feats, probs = inception.files(files, feats_dir / f"{tag}_eval1000.npz")
        clip_img = clip(files, [q["prompt"] for q in prompts["eval1000"]])
        recall = object_recall(ref["targets"], detector(files))
        named = [r for r in recall if r is not None]
        fid, fid_sd = fid_ref.with_spread(feats)
        kid_value, kid_ci = kid(feats, real, n_boot=1000)
        is_mean, is_sd = inception_score(probs)
        precision, recall_pr = precision_recall(feats, real)
        row = {"step": step, "fid": fid, "fid_sd": fid_sd, "kid_x1000": kid_value, "kid_ci": list(kid_ci),
               "is": is_mean, "is_sd": is_sd, "precision": precision, "recall": recall_pr,
               "clip_score": mean_ci(clip_img), "object_recall": mean_ci(named),
               "clip_per_image": [round(float(c), 4) for c in clip_img], "recall_per_image": recall}
        for n, r in runs.items():
            d, ci = paired_delta(lambda a, i: fid_ref(a, i), run_feats[n], feats, n_boot=200)
            row[f"vs {n}"] = {"clip": mean_diff(r["clip_per_image"], clip_img),
                              "object_recall": recall_diff(r["recall_per_image"], recall), "fid": [d, list(ci)]}
        nfiles = [gen_root / f"{tag}_novel50" / f"{i:012d}.jpg" for i in ids["novel50"]]
        nclip = clip(nfiles, [q["prompt"] for q in prompts["novel50"]])
        row["novel50"] = {"clip_score": mean_ci(nclip), "clip_per_image": [round(float(c), 4) for c in nclip],
                          "zero_scores": int(np.sum(np.asarray(nclip) == 0))}
        for n in ("baseline_novel50", f"{args.variant}_novel50"):
            row["novel50"][f"vs {n}"] = mean_diff(novel_ref[n]["clip_per_image"], nclip)
        results[tag] = row
        out_path.write_text(json.dumps(results, indent=1, default=float))
        print(f"{tag}: CLIP {row['clip_score'][0]:.2f}, objects {row['object_recall'][0]:.3f}, FID {fid:.1f}, "
              f"IS {is_mean:.1f}, novel CLIP {row['novel50']['clip_score'][0]:.2f}")


if __name__ == "__main__":
    main()
