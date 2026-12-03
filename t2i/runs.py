import json
import time
from pathlib import Path

from tqdm.auto import tqdm

from .utils import read_jsonl, to_pil

BASELINE = {"prompt_set": "subset250", "sampler": "dpmpp_2m", "steps": 25, "guidance": 7.5, "spacing": None,
            "karras": False, "alpha": 1.0, "embedding": "clip_last", "unet": "frozen"}

SAMPLERS = ["ddpm", "ddim", "pndm", "euler", "dpmpp_2m"]
STEPS = [10, 25, 50, 100]
GUIDANCE = [1, 2, 3, 5, 7.5, 10, 15]
ALPHAS = [0.25, 0.5, 0.75, 1.0, 1.25]
SPACINGS = ["leading", "trailing"]


def run_config(name, group, **changes):
    cfg = {"name": name, "group": group, **BASELINE, **changes}
    unknown = set(changes) - set(BASELINE)
    if unknown:
        raise ValueError(f"unknown settings {unknown}")
    return cfg


def m2_configs():
    """Every Milestone 2 run: one factor changed at a time from the baseline, on the 250-prompt subset."""
    cfgs = [run_config("baseline", "baseline")]
    cfgs += [run_config(f"w{w:g}", "guidance", guidance=float(w)) for w in GUIDANCE if w != BASELINE["guidance"]]
    cfgs += [run_config(f"spacing_{s}", "schedule", spacing=s) for s in SPACINGS]
    cfgs += [run_config("karras", "schedule", karras=True)]
    cfgs += [run_config(f"alpha{a:g}", "strength", alpha=a) for a in ALPHAS if a != BASELINE["alpha"]]
    cfgs += [run_config(f"{s}_{n}", "sampler", sampler=s, steps=n) for s in SAMPLERS for n in STEPS
             if (s, n) != (BASELINE["sampler"], BASELINE["steps"])]
    cfgs += [run_config("clip_penultimate", "embedding", embedding="clip_penultimate")]
    cfgs += [run_config(e, "embedding", embedding=e) for e in ("clip_adapter", "bert_adapter")]
    cfgs += [run_config("lora", "finetune", unet="lora")]
    return cfgs


def m3_configs():
    """Milestone 3 sensitivity runs: the guidance sweep repeated for the BERT adapter and for LoRA."""
    cfgs = []
    for w in (2, 5, 10, 15):
        cfgs.append(run_config(f"bert_adapter_w{w:g}", "guidance_embedding", embedding="bert_adapter", guidance=float(w)))
        cfgs.append(run_config(f"lora_w{w:g}", "guidance_embedding", unet="lora", guidance=float(w)))
    return cfgs


NOVEL_SOURCES = ["baseline", "alpha1.25", "clip_adapter", "bert_adapter", "lora"]


def m3_extra_configs():
    """The alpha = 1.25 anchor, which had the best prompt alignment in Milestone 2, and runs of five
    Milestone 2 settings on the 50 team-written prompts outside COCO."""
    by_name = {c["name"]: c for c in m2_configs()}
    novel = [dict(by_name[n], name=f"{n}_novel50", group="novel", prompt_set="novel50") for n in NOVEL_SOURCES]
    return [anchor_config(by_name["alpha1.25"])] + novel


def diversity_configs(anchor, extra_seeds=3, n=50):
    """The settings of a 1,000-prompt anchor on the extra seeds of the diversity prompts."""
    return [dict(anchor, name=f"{anchor['name']}_div{k}", group="diversity", prompt_set=f"div{n}_seed{k}")
            for k in range(1, extra_seeds + 1)]


def all_configs(repo, store):
    """Every run config by name: the M2 and M3 sweeps, the anchors written by notebook 05 and their diversity runs."""
    cfgs = load_configs(Path(repo) / "configs" / "m2") + load_configs(Path(repo) / "configs" / "m3")
    cfgs += load_configs(Path(store) / "configs" / "anchors")
    cfgs += [d for a in cfgs if a["group"] == "anchor" for d in diversity_configs(a)]
    return {c["name"]: c for c in cfgs}


def anchor_config(source, name=None):
    """The same settings as a 250-prompt run, on all 1,000 eval prompts."""
    cfg = dict(source, prompt_set="eval1000", group="anchor")
    cfg["name"] = name or f"{source['name']}_1000"
    return cfg


def load_configs(folder):
    return [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))]


def finished_ids(out):
    manifest = out / "manifest.jsonl"
    if not manifest.exists():
        return set()
    return {r["image_id"] for r in read_jsonl(manifest) if (out / r["file"]).exists()}


def generate_run(cfg, prompts, bank, gen_root, batch_size=4, quality=95):
    """Generate one configuration. Finished images are skipped, so an interrupted run resumes where it stopped."""
    out = Path(gen_root) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    done = finished_ids(out)
    todo = [p for p in prompts if p["image_id"] not in done]
    if not todo:
        return out
    model = bank.diffusion(cfg["unet"])
    cond_model = bank.conditioner(cfg["embedding"])
    null = cond_model.null()
    with open(out / "manifest.jsonl", "a") as log:
        for i in tqdm(range(0, len(todo), batch_size), desc=cfg["name"]):
            batch = todo[i:i + batch_size]
            start = time.time()
            cond = cond_model.encode([p["prompt"] for p in batch])
            images = model.generate(cond, null, cfg["sampler"], cfg["steps"], cfg["guidance"],
                                    seeds=[p["seed"] for p in batch], alpha=cfg["alpha"],
                                    spacing=cfg["spacing"], karras=cfg["karras"])
            images, flags = bank.safety(images)
            seconds = (time.time() - start) / len(batch)
            for p, img, flag in zip(batch, images, flags):
                file = f"{p['image_id']:012d}.jpg"
                to_pil(img).save(out / file, quality=quality)
                log.write(json.dumps({"image_id": p["image_id"], "file": file, "prompt": p["prompt"],
                                      "seed": p["seed"], "nsfw": flag, "seconds": round(seconds, 3)}) + "\n")
            log.flush()
    return out
