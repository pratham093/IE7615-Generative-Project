"""Scores used to tune the sweeps: OpenCLIP ViT-H/14 CLIP score and KID on clean-fid Inception features.

Real and generated images go through the same loader and resizing. Inception features are cached
per run so Milestone 3 can add FID, precision and recall without recomputing them.
"""
import json
import os
from pathlib import Path

import numpy as np
import open_clip
import torch
from cleanfid import fid as cfid
from cleanfid.features import build_feature_extractor
from PIL import Image

from .config import EVAL_CLIP


class ClipScore:
    """CLIP score = 100 * max(cos(image, text), 0) with OpenCLIP ViT-H/14, a different model from the conditioning CLIP."""

    def __init__(self, device="cuda"):
        name, tag = EVAL_CLIP
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            name, pretrained=tag, device=device, precision="fp16" if device == "cuda" else "fp32")
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(name)
        self.device = device

    def __call__(self, files, prompts, batch_size=32):
        out = [self.images([Image.open(f).convert("RGB") for f in files[i:i + batch_size]], prompts[i:i + batch_size])
               for i in range(0, len(files), batch_size)]
        return np.concatenate(out)

    @torch.no_grad()
    def images(self, images, prompts):
        """Scores PIL images against their prompts, used by the live demo."""
        # open_clip keeps some parameters in fp32 under precision="fp16", so take the patch conv's dtype
        dtype = self.model.visual.conv1.weight.dtype
        pixels = torch.stack([self.preprocess(im) for im in images])
        img = self.model.encode_image(pixels.to(self.device, dtype))
        txt = self.model.encode_text(self.tokenizer(list(prompts)).to(self.device))
        cos = torch.nn.functional.cosine_similarity(img.float(), txt.float(), dim=-1)
        return (100 * cos.clamp_min(0)).cpu().numpy()


class InceptionFeatures:
    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.model = build_feature_extractor("clean", device=self.device, use_dataparallel=False)
        self.workers = 0 if os.name == "nt" else min(4, os.cpu_count() or 1)

    def folder(self, folder, cache=None):
        if cache is not None and Path(cache).exists():
            return np.load(cache)["features"]
        feats = cfid.get_folder_features(str(folder), self.model, num_workers=self.workers, batch_size=32,
                                         device=self.device, mode="clean", verbose=False)
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, features=feats)
        return feats


def _poly_kernel(a, b):
    return (a @ b.T / a.shape[1] + 1) ** 3


def kid(gen, real, n_boot=0, seed=0):
    """Unbiased squared MMD with the cubic polynomial kernel over all images (KID), times 1000.

    With n_boot > 0 also a 95% bootstrap interval from resampling the generated images.
    """
    gen, real = gen.astype(np.float64), real.astype(np.float64)
    kxx, kyy, kxy = _poly_kernel(gen, gen), _poly_kernel(real, real), _poly_kernel(gen, real)
    n = len(real)
    yy = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))

    def mmd(idx):
        # a bootstrap sample repeats images, and a copy paired with itself would inflate the within-set term
        sub = kxx[np.ix_(idx, idx)]
        return sub[idx[:, None] != idx[None, :]].mean() + yy - 2 * kxy[idx].mean()

    value = 1000 * mmd(np.arange(len(gen)))
    if not n_boot:
        return value, None
    rng = np.random.default_rng(seed)
    boots = [1000 * mmd(rng.integers(0, len(gen), len(gen))) for _ in range(n_boot)]
    return value, tuple(np.percentile(boots, [2.5, 97.5]))


def mean_ci(values, n_boot=2000, seed=0):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(1)
    return float(values.mean()), tuple(np.percentile(boots, [2.5, 97.5]))


def score_run(run_dir, clip_score, inception, real_feats, feature_dir, n_boot=1000):
    """CLIP score, KID and safety-filter count for one generated run, saved next to it as scores.json."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    rows = [json.loads(l) for l in (run_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    rows = {r["image_id"]: r for r in rows}.values()
    rows = sorted(rows, key=lambda r: r["image_id"])
    files = [run_dir / r["file"] for r in rows]
    clip = clip_score(files, [r["prompt"] for r in rows])
    feats = inception.folder(run_dir, Path(feature_dir) / f"{cfg['name']}_{len(rows)}.npz")
    kid_value, kid_ci = kid(feats, real_feats, n_boot=n_boot)
    clip_mean, clip_ci = mean_ci(clip)
    result = {**cfg, "images": len(rows), "nsfw_flagged": int(sum(r["nsfw"] for r in rows)),
              "sec_per_image": float(np.mean([r["seconds"] for r in rows])),
              "clip_score": clip_mean, "clip_ci": clip_ci, "kid_x1000": kid_value, "kid_ci": kid_ci,
              "clip_per_image": {str(r["image_id"]): round(float(c), 4) for r, c in zip(rows, clip)}}
    (run_dir / "scores.json").write_text(json.dumps(result, indent=1))
    return result
