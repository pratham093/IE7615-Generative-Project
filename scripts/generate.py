"""Generate one image per prompt with Stable Diffusion v1.5 and our guidance loop.

    python scripts/generate.py --prompts prompts/m1_custom.txt --out results/samples \
        --scheduler ddim --steps 50 --guidance 7.5 --seed 42
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.config import SEED
from t2i.diffusion import SCHEDULERS, LatentDiffusion
from t2i.text import ClipTextEncoder
from t2i.utils import default_dtype, get_device, to_pil


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", required=True, help="text file, one prompt per line")
    p.add_argument("--out", default="results/samples")
    p.add_argument("--scheduler", default="ddim", choices=sorted(SCHEDULERS))
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--layer", default="last", choices=["last", "penultimate"])
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    prompts = [l.strip() for l in Path(args.prompts).read_text().splitlines() if l.strip()]
    device = get_device()
    dtype = default_dtype(device)
    text = ClipTextEncoder(device=device, dtype=dtype)
    model = LatentDiffusion(device=device, dtype=dtype)
    cond, _ = text.encode(prompts, layer=args.layer)
    uncond, _ = text.encode([""], layer=args.layer)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for i, prompt in enumerate(prompts):
        start = time.time()
        image = model.generate(cond[i:i + 1], uncond, args.scheduler, args.steps, args.guidance, args.seed + i)[0]
        name = f"{i:02d}.png"
        to_pil(image).save(out / name)
        log.append({"file": name, "prompt": prompt, "seed": args.seed + i, "seconds": round(time.time() - start, 2)})
        print(name, prompt)
    settings = {k: getattr(args, k) for k in ("scheduler", "steps", "guidance", "layer")}
    (out / "samples.json").write_text(json.dumps({"settings": settings, "images": log}, indent=2))


if __name__ == "__main__":
    main()
