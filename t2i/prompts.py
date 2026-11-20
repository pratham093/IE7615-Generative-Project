import json
import random
from collections import defaultdict
from pathlib import Path

from .config import SEED

SEED_OFFSET = 10_000


def build_prompt_sets(meta, subset_size=250, seed=SEED):
    """eval1000: every eval image's primary caption with a stored seed. subset250: a supercategory-stratified
    draw from it. A prompt keeps the same seed in every configuration, so comparisons are paired."""
    rows = sorted((r for r in meta if r["split"] == "eval"), key=lambda r: r["image_id"])
    eval_set = [{"image_id": r["image_id"], "prompt": r["caption"], "seed": SEED_OFFSET + i,
                 "supercategory": r["supercategory"], "file": r["file"]} for i, r in enumerate(rows)]

    groups = defaultdict(list)
    for p in eval_set:
        groups[p["supercategory"]].append(p)
    raw = {k: subset_size * len(v) / len(eval_set) for k, v in groups.items()}
    quota = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: (int(raw[k]) - raw[k], k))[:subset_size - sum(quota.values())]:
        quota[k] += 1
    rng = random.Random(seed)
    subset = [p for k in sorted(groups) for p in rng.sample(groups[k], quota[k])]
    subset.sort(key=lambda p: p["image_id"])
    return {"eval1000": eval_set, "subset250": subset}


def save_prompt_sets(sets, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        (folder / f"{name}.json").write_text(json.dumps(rows, indent=1))


def load_prompt_set(folder, name):
    return json.loads((Path(folder) / f"{name}.json").read_text())
