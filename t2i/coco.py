import csv
import io
import json
import random
import threading
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image
from tqdm.auto import tqdm

from . import config as C
from .alignment import ClipScorer
from .captions import clean_captions
from .utils import write_jsonl


def download_file(url, dest):
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(part, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for block in r.iter_content(1 << 20):
                f.write(block)
                bar.update(len(block))
    part.rename(dest)
    return dest


def build_index(zip_path, coco_split):
    """One record per COCO image: size, url, dominant supercategory, object names and captions."""
    with zipfile.ZipFile(zip_path) as zf:
        caps = json.loads(zf.read(f"annotations/captions_{coco_split}.json"))
        inst = json.loads(zf.read(f"annotations/instances_{coco_split}.json"))

    supercat = {c["id"]: c["supercategory"] for c in inst["categories"]}
    name = {c["id"]: c["name"] for c in inst["categories"]}
    area, objects = defaultdict(Counter), defaultdict(set)
    for a in inst["annotations"]:
        area[a["image_id"]][supercat[a["category_id"]]] += a["area"]
        objects[a["image_id"]].add(name[a["category_id"]])
    raw = defaultdict(list)
    for a in caps["annotations"]:
        raw[a["image_id"]].append(a["caption"])

    index = []
    for img in caps["images"]:
        i = img["id"]
        index.append({
            "image_id": i,
            "coco_split": coco_split,
            "width": img["width"],
            "height": img["height"],
            "url": img["coco_url"],
            "supercategory": area[i].most_common(1)[0][0] if area[i] else None,
            "objects": sorted(objects[i]),
            "raw_captions": raw[i],
            "captions": clean_captions(raw[i]),
        })
    return index


def load_index(cache_dir, coco_split):
    cache_dir = Path(cache_dir)
    path = cache_dir / f"index_{coco_split}.json"
    if path.exists():
        return json.loads(path.read_text())
    zip_path = download_file(C.COCO_ANNOTATIONS_URL, cache_dir / "annotations_trainval2017.zip")
    index = build_index(zip_path, coco_split)
    path.write_text(json.dumps(index))
    return index


def metadata_reject(rec):
    w, h = rec["width"], rec["height"]
    if rec["supercategory"] is None:
        return "no_objects"
    if min(w, h) < C.MIN_SIDE:
        return "small"
    if max(w, h) / min(w, h) > C.MAX_ASPECT:
        return "aspect"
    if len(rec["captions"]) < C.MIN_CAPTIONS:
        return "few_captions"
    return None


def balanced_quota(counts, total):
    """Equal share per group; a group's shortfall is filled by the others in proportion to their spare images."""
    total = min(total, sum(counts.values()))
    share = total // len(counts)
    quota = {k: min(c, share) for k, c in counts.items()}
    while (left := total - sum(quota.values())) > 0:
        spare = {k: counts[k] - quota[k] for k in sorted(counts) if counts[k] > quota[k]}
        room = sum(spare.values())
        raw = {k: left * s / room for k, s in spare.items()}
        add = {k: min(spare[k], int(raw[k])) for k in spare}
        rest = left - sum(add.values())
        for k in sorted(spare, key=lambda k: (int(raw[k]) - raw[k], k)):
            if rest == 0:
                break
            if add[k] < spare[k]:
                add[k] += 1
                rest -= 1
        if not any(add.values()):
            break
        for k, a in add.items():
            quota[k] += a
    return quota


def group_shuffled(records, seed):
    groups = defaultdict(list)
    for r in records:
        groups[r["supercategory"]].append(r)
    rng = random.Random(seed)
    for k in sorted(groups):
        groups[k].sort(key=lambda r: r["image_id"])
        rng.shuffle(groups[k])
    return dict(groups)


def center_square(img, size):
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.Resampling.LANCZOS)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def looks_grayscale(img, tol=2.0):
    if img.mode in ("1", "L", "LA", "I", "I;16", "F"):
        return True
    small = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float32)
    return float(np.abs(small - small.mean(axis=2, keepdims=True)).mean()) < tol


_local = threading.local()


def _session():
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def fetch_and_prepare(rec, out_dir, size, retries=3):
    dest = Path(out_dir) / f"{rec['image_id']:012d}.jpg"
    if dest.exists():
        return rec["image_id"], "ok"
    for attempt in range(retries):
        try:
            r = _session().get(rec["url"], timeout=30)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content))
            img.load()
            break
        except Exception:
            if attempt == retries - 1:
                return rec["image_id"], "error"
            time.sleep(2 ** attempt)
    if looks_grayscale(img):
        return rec["image_id"], "gray"
    center_square(img.convert("RGB"), size).save(dest, quality=95)
    return rec["image_id"], "ok"


def download_images(records, out_dir, size=C.IMAGE_SIZE, workers=32):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        jobs = pool.map(lambda r: fetch_and_prepare(r, out_dir, size), records)
        return dict(tqdm(jobs, total=len(records), desc=f"images -> {Path(out_dir).name}"))


def build_dataset(out_dir, cache_dir, splits=C.SPLITS, seed=C.SEED, size=C.IMAGE_SIZE,
                  clip_drop_percent=C.CLIP_DROP_PERCENT, device="cuda"):
    """Curate a class-balanced COCO Captions subset and write images, metadata.jsonl, pairs.csv, stats.json."""
    out_dir = Path(out_dir)
    stats = {"seed": seed, "image_size": size, "clip_filter_model": C.CLIP_FILTER_MODEL,
             "clip_filter_split": "train", "clip_drop_percent": clip_drop_percent, "splits": {}}
    candidates = {}

    for split, (coco_split, target) in splits.items():
        index = load_index(cache_dir, coco_split)
        rejects = Counter(metadata_reject(r) for r in index)
        pool = [r for r in index if metadata_reject(r) is None]
        groups = group_shuffled(pool, seed)
        quota = balanced_quota({k: len(v) for k, v in groups.items()}, int(target * C.CANDIDATE_SPARE))
        cands = [r for k in sorted(groups) for r in groups[k][:quota[k]]]
        status = download_images(cands, out_dir / "images" / split, size)
        candidates[split] = [r for r in cands if status[r["image_id"]] == "ok"]
        stats["splits"][split] = {
            "coco_split": coco_split,
            "target": target,
            "index_images": len(index),
            "index_captions": sum(len(r["raw_captions"]) for r in index),
            "metadata_rejects": {k: v for k, v in rejects.items() if k},
            "pool_images": len(pool),
            "pool_supercategories": dict(Counter(r["supercategory"] for r in pool)),
            "candidates": len(cands),
            "download": dict(Counter(status.values())),
        }

    scorer = ClipScorer(C.CLIP_FILTER_MODEL, device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
    train_scores = []
    for split, recs in candidates.items():
        owners, texts = [], []
        for n, r in enumerate(recs):
            owners += [n] * len(r["captions"])
            texts += r["captions"]
        tokens = scorer.token_counts(texts)
        if split == "train":
            files = [out_dir / "images" / split / f"{r['image_id']:012d}.jpg" for r in recs]
            img_feats = scorer.image_features(files)
            scores = (scorer.text_features(texts) * img_feats[owners]).sum(-1).tolist()
            train_scores += [s for s, t in zip(scores, tokens) if t <= C.MAX_TOKENS]
        else:
            scores = [None] * len(texts)
        pos = 0
        for r in recs:
            k = len(r["captions"])
            r["_scores"], r["_tokens"] = scores[pos:pos + k], tokens[pos:pos + k]
            pos += k
    threshold = float(np.percentile(train_scores, clip_drop_percent))
    stats["clip_threshold"] = threshold
    del scorer
    if device == "cuda":
        torch.cuda.empty_cache()

    rng = random.Random(seed + 1)
    rows, pairs = [], []
    for split, recs in candidates.items():
        valid, too_long, low_clip = [], 0, 0
        for r in recs:
            kept, kept_scores, dropped = [], [], []
            for cap, s, t in zip(r["captions"], r["_scores"], r["_tokens"]):
                score = None if s is None else round(s, 4)
                if t > C.MAX_TOKENS:
                    too_long += 1
                    dropped.append({"caption": cap, "reason": "tokens", "clip": score})
                elif s is not None and s < threshold:
                    low_clip += 1
                    dropped.append({"caption": cap, "reason": "clip", "clip": score})
                else:
                    kept.append(cap)
                    kept_scores.append(score)
            r["_kept"], r["_kept_scores"], r["_dropped"] = kept, kept_scores, dropped
            if len(kept) >= C.MIN_CAPTIONS:
                valid.append(r)

        target = splits[split][1]
        groups = defaultdict(list)
        for r in valid:
            groups[r["supercategory"]].append(r)
        quota = balanced_quota({k: len(v) for k, v in groups.items()}, target)
        chosen = sorted((r for k in groups for r in groups[k][:quota[k]]), key=lambda r: r["image_id"])
        chosen_ids = {r["image_id"] for r in chosen}
        for r in recs:
            if r["image_id"] not in chosen_ids:
                (out_dir / "images" / split / f"{r['image_id']:012d}.jpg").unlink(missing_ok=True)

        for r in chosen:
            primary = rng.randrange(len(r["_kept"]))
            file = f"images/{split}/{r['image_id']:012d}.jpg"
            rows.append({
                "image_id": r["image_id"],
                "split": split,
                "file": file,
                "coco_split": r["coco_split"],
                "coco_url": r["url"],
                "orig_size": [r["width"], r["height"]],
                "supercategory": r["supercategory"],
                "objects": r["objects"],
                "caption": r["_kept"][primary],
                "captions": r["_kept"],
                "clip_scores": r["_kept_scores"],
                "raw_captions": r["raw_captions"],
                "dropped": r["_dropped"],
            })
            for j, (cap, s) in enumerate(zip(r["_kept"], r["_kept_scores"])):
                pairs.append([r["image_id"], split, file, j, cap, s, int(j == primary)])

        stats["splits"][split].update({
            "captions_after_cleaning": sum(len(r["captions"]) for r in recs),
            "captions_too_long": too_long,
            "captions_low_clip": low_clip,
            "valid_images": len(valid),
            "selected_images": len(chosen),
            "selected_captions": sum(len(r["_kept"]) for r in chosen),
            "selected_supercategories": dict(Counter(r["supercategory"] for r in chosen)),
        })

    write_jsonl(rows, out_dir / "metadata.jsonl")
    with open(out_dir / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "split", "file", "caption_idx", "caption", "clip_score", "primary"])
        w.writerows(pairs)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats
