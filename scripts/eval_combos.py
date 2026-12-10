"""Generate and score combinations of the settings that each won one measure on their own.

    python scripts/eval_combos.py --ref REF_DIR select [--confirm-top 2]
    python scripts/eval_combos.py --ref REF_DIR confirm NAME [NAME ...]

Trained weights come from <store>/weights/<tag>/train/<variant>/final.pt, so the 40,000-step CLIP adapter and the
4,000- or 40,000-step LoRA can be combined with any sampling setting. select runs every combination whose weights
exist on the 250-prompt subset, next to the baseline generated in the same job, and ranks them by a rule fixed
before any result: the highest CLIP score among those whose KID is no higher than the baseline's. confirm runs
combinations on the 1,000 eval prompts and the 50 own prompts with the metrics and paired comparisons of
Milestone 3. REF_DIR holds real_eval1000.npz, real_references.json, novel_prompts.json and <run>.json and .npz of
the Milestone 3 runs to compare against. Results go to <store>/results/combos.json.
"""
import argparse
import gc
import json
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

# name -> (weights tag, changes from the baseline)
COMBOS = {
    "baseline": ("4k", {}),
    "alpha1.25": ("4k", {"alpha": 1.25}),
    "alpha1.25_w5": ("4k", {"alpha": 1.25, "guidance": 5.0}),
    "alpha1.25_w3": ("4k", {"alpha": 1.25, "guidance": 3.0}),
    "alpha1.5": ("4k", {"alpha": 1.5}),
    "clip_adapter40k": ("40k", {"embedding": "clip_adapter"}),
    "clip_adapter40k_alpha1.25": ("40k", {"embedding": "clip_adapter", "alpha": 1.25}),
    "clip_adapter40k_alpha1.25_w5": ("40k", {"embedding": "clip_adapter", "alpha": 1.25, "guidance": 5.0}),
    "lora_alpha1.25": ("4k", {"unet": "lora", "alpha": 1.25}),
    "lora40k": ("40k", {"unet": "lora"}),
    "lora40k_alpha1.25": ("40k", {"unet": "lora", "alpha": 1.25}),
}
RULE = "highest CLIP score among combinations whose KID x 1000 is no higher than the baseline's, 250 prompts"
REFS_1000 = ("baseline_1000", "alpha1.25_1000")
REFS_NOVEL = ("baseline_novel50", "alpha1.25_novel50")
# already scored on all 1,000 prompts, by Milestone 3 or the long-training evaluation
ON_1000 = {"alpha1.25", "clip_adapter40k", "lora40k"}


def weights_needed(changes):
    names = [changes["embedding"]] if changes.get("embedding") in ("clip_adapter", "bert_adapter") else []
    return names + (["lora"] if changes.get("unet") == "lora" else [])


def available(store, name):
    tag, changes = COMBOS[name]
    return all((store / "weights" / tag / "train" / v / "final.pt").exists() for v in weights_needed(changes))


def check_weights(store, names):
    for tag in sorted({COMBOS[n][0] for n in names}):
        for v in sorted({v for n in names if COMBOS[n][0] == tag for v in weights_needed(COMBOS[n][1])}):
            step = torch.load(store / "weights" / tag / "train" / v / "final.pt", map_location="cpu")["step"]
            print(f"weights {tag}/{v}: trained for {step} steps", flush=True)
            assert step == int(tag[:-1]) * 1000, f"{tag}/{v} holds the weights of step {step}"


def generate(store, names, sets, prompts):
    gen_root, by_tag = store / "gen", {}
    for n in names:
        tag, changes = COMBOS[n]
        for s in sets:
            cfg = run_config(f"{n}_{s}", "combo", prompt_set=s, **changes)
            if len(finished_ids(gen_root / cfg["name"])) < len(prompts[s]):
                by_tag.setdefault(tag, []).append(cfg)
    for tag, cfgs in by_tag.items():
        bank = ModelBank(store / "weights" / tag, device="cuda")
        for cfg in cfgs:
            generate_run(cfg, prompts[cfg["prompt_set"]], bank, gen_root, batch_size=8)
        del bank
        gc.collect()
        torch.cuda.empty_cache()


def mean_diff(a, b):
    d, ci = paired_delta(lambda x, i: x[i].mean(), np.asarray(a, float), np.asarray(b, float))
    return [d, list(ci)]


def recall_diff(a, b):
    keep = [k for k, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None]
    return mean_diff([a[k] for k in keep], [b[k] for k in keep])


class Scorer:
    def __init__(self, store, ref_dir, prompts):
        self.store, self.prompts = store, prompts
        self.ids = {s: [q["image_id"] for q in prompts[s]] for s in prompts}
        ref = json.loads((ref_dir / "real_references.json").read_text())
        self.targets = dict(zip(self.ids["eval1000"], ref["targets"]))
        self.real = np.load(ref_dir / "real_eval1000.npz")["features"]
        self.fid_ref = FrechetReference(self.real)
        self.inception, self.clip, self.detector = InceptionPass("cuda"), ClipScore("cuda"), ObjectDetector("cuda")

    def __call__(self, run, s):
        files = [self.store / "gen" / run / f"{i:012d}.jpg" for i in self.ids[s]]
        clip_img = self.clip(files, [q["prompt"] for q in self.prompts[s]])
        row = {"clip_score": mean_ci(clip_img), "clip_per_image": [round(float(c), 4) for c in clip_img]}
        if s == "novel50":
            row["zero_scores"] = int(np.sum(np.asarray(clip_img) == 0))
            return row, None
        feats, probs = self.inception.files(files, self.store / "features" / f"{run}.npz")
        recall = object_recall([self.targets[i] for i in self.ids[s]], self.detector(files))
        kid_value, kid_ci = kid(feats, self.real, n_boot=1000)
        is_mean, is_sd = inception_score(probs)
        fid, fid_sd = self.fid_ref.with_spread(feats)
        row.update(fid=fid, fid_sd=fid_sd, kid_x1000=kid_value, kid_ci=list(kid_ci), **{"is": is_mean, "is_sd": is_sd},
                   object_recall=mean_ci([r for r in recall if r is not None]), recall_per_image=recall)
        if s == "eval1000":
            row["precision"], row["recall"] = precision_recall(feats, self.real)
        return row, feats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    sel = sub.add_parser("select")
    sel.add_argument("--confirm-top", type=int, default=0)
    con = sub.add_parser("confirm")
    con.add_argument("names", nargs="+", choices=list(COMBOS))
    args = p.parse_args()

    store, ref_dir = store_dir(), Path(args.ref)
    out_path = store / "results" / "combos.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    (store / "features").mkdir(exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else {"select": {}, "confirm": {}}
    save = lambda: out_path.write_text(json.dumps(results, indent=1, default=float))
    prompts = {s: load_prompt_set(store / "prompts", s) for s in ("subset250", "eval1000", "novel50")}
    scorer = None

    if args.cmd == "select":
        names = [n for n in COMBOS if available(store, n)]
        print("skipped, weights missing:", [n for n in COMBOS if n not in names], flush=True)
        check_weights(store, names)
        generate(store, names, ["subset250"], prompts)
        scorer = Scorer(store, ref_dir, prompts)
        if "baseline" not in results["select"]:
            row, _ = scorer("baseline_subset250", "subset250")
            # the same prompts and seeds were generated on a T4 for Milestone 3: a check across GPUs
            t4 = json.loads((ref_dir / "baseline_1000.json").read_text())
            t4_clip = dict(zip(t4["image_ids"], t4["clip_per_image"]))
            row["vs T4 baseline"] = mean_diff([t4_clip[i] for i in scorer.ids["subset250"]], row["clip_per_image"])
            results["select"]["baseline"] = row
            save()
        base = results["select"]["baseline"]
        for n in names:
            if n == "baseline" or n in results["select"]:
                continue
            row, _ = scorer(f"{n}_subset250", "subset250")
            row["vs baseline"] = {"clip": mean_diff(base["clip_per_image"], row["clip_per_image"]),
                                  "object_recall": recall_diff(base["recall_per_image"], row["recall_per_image"])}
            results["select"][n] = row
            save()
        rows, base_kid = results["select"], base["kid_x1000"]
        ranked = sorted((n for n in rows if n != "baseline"),
                        key=lambda n: (rows[n]["kid_x1000"] > base_kid, -rows[n]["clip_score"][0]))
        results["selection"] = {"rule": RULE, "baseline_kid_x1000": base_kid, "ranking": ranked,
                                "eligible": [n for n in ranked if rows[n]["kid_x1000"] <= base_kid]}
        save()
        for n in ["baseline"] + ranked:
            r = rows[n]
            print(f"{n:30s} CLIP {r['clip_score'][0]:6.2f}  KID {r['kid_x1000']:5.2f}  "
                  f"objects {r['object_recall'][0]:.3f}  FID {r['fid']:6.1f}", flush=True)
        top = [n for n in ranked if n not in ON_1000][:args.confirm_top]
        todo = [n for n in top if n not in results["confirm"]]
    else:
        todo = args.names

    if todo:
        print("confirming", todo, flush=True)
        generate(store, todo, ["eval1000", "novel50"], prompts)
        scorer = scorer or Scorer(store, ref_dir, prompts)
        refs = {n: json.loads((ref_dir / f"{n}.json").read_text()) for n in REFS_1000 if (ref_dir / f"{n}.json").exists()}
        ref_feats = {n: np.load(ref_dir / f"{n}.npz")["features"] for n in refs}
        novel_ref = json.loads((ref_dir / "novel_prompts.json").read_text())
        for n in todo:
            row, feats = scorer(f"{n}_eval1000", "eval1000")
            for r, ref in refs.items():
                assert ref["image_ids"] == scorer.ids["eval1000"], f"{r} is not on the same prompts"
                d, ci = paired_delta(lambda a, i: scorer.fid_ref(a, i), ref_feats[r], feats, n_boot=200)
                row[f"vs {r}"] = {"clip": mean_diff(ref["clip_per_image"], row["clip_per_image"]),
                                  "object_recall": recall_diff(ref["recall_per_image"], row["recall_per_image"]),
                                  "fid": [d, list(ci)]}
            nrow, _ = scorer(f"{n}_novel50", "novel50")
            for r in REFS_NOVEL:
                nrow[f"vs {r}"] = mean_diff(novel_ref[r]["clip_per_image"], nrow["clip_per_image"])
            results["confirm"][n] = {"eval1000": row, "novel50": nrow}
            save()
            print(f"{n}: CLIP {row['clip_score'][0]:.2f}, objects {row['object_recall'][0]:.3f}, FID {row['fid']:.1f}, "
                  f"KID {row['kid_x1000']:.2f}, novel CLIP {nrow['clip_score'][0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
