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
    quota = largest_remainder(groups, subset_size)
    rng = random.Random(seed)
    subset = [p for k in sorted(groups) for p in rng.sample(groups[k], quota[k])]
    subset.sort(key=lambda p: p["image_id"])
    return {"eval1000": eval_set, "subset250": subset}


def largest_remainder(groups, total):
    """Split total over the groups in proportion to their sizes, rounding by largest remainder."""
    size = sum(len(v) for v in groups.values())
    raw = {k: total * len(v) / size for k, v in groups.items()}
    quota = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: (int(raw[k]) - raw[k], k))[:total - sum(quota.values())]:
        quota[k] += 1
    return quota


def build_diversity_sets(subset, n=50, extra_seeds=3, seed=SEED):
    """n prompts of the sweep subset, stratified by supercategory, each with extra_seeds new seeds.

    Seed 0 of every prompt is its stored seed, whose image already exists in the anchor runs, so the
    sets div50_seed1..k only hold the additional seeds. LPIPS between the seeds of a prompt measures diversity.
    """
    groups = defaultdict(list)
    for p in subset:
        groups[p["supercategory"]].append(p)
    quota = largest_remainder(groups, n)
    rng = random.Random(seed + 1)
    pick = sorted((p for k in sorted(groups) for p in rng.sample(groups[k], quota[k])), key=lambda p: p["image_id"])
    return {f"div{n}_seed{k}": [dict(p, seed=p["seed"] + 100_000 * k) for p in pick] for k in range(1, extra_seeds + 1)}


def load_novel_prompts(path, id_offset=10_000_000, seed_offset=20_000):
    """Team-written prompts outside COCO (a TSV of category and prompt). They have no real photo, so the ids are
    synthetic and only prompt alignment is scored."""
    lines = [l.rstrip("\n").split("\t") for l in Path(path).read_text().splitlines()[1:] if l.strip()]
    return [{"image_id": id_offset + i, "prompt": prompt, "seed": seed_offset + i, "category": cat,
             "supercategory": None, "file": None} for i, (cat, prompt) in enumerate(lines)]


def save_prompt_sets(sets, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        (folder / f"{name}.json").write_text(json.dumps(rows, indent=1))


def load_prompt_set(folder, name):
    return json.loads((Path(folder) / f"{name}.json").read_text())
