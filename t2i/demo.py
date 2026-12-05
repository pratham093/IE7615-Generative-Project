"""Live demo: one prompt through every text representation from the same seed, a guidance sweep, and free settings.

Every request is logged with its images, so the prompts typed during the presentation can be reviewed later.
"""
import json
import time
from datetime import datetime
from itertools import groupby
from pathlib import Path

import torch

from .utils import to_pil

# label -> (embedding, unet)
REPRESENTATIONS = {
    "CLIP (baseline)": ("clip_last", "frozen"),
    "CLIP penultimate layer": ("clip_penultimate", "frozen"),
    "CLIP + adapter": ("clip_adapter", "frozen"),
    "BERT + adapter": ("bert_adapter", "frozen"),
    "LoRA": ("clip_last", "lora"),
}
# compare tab: panel label, representation, conditioning strength
PANELS = [
    ("CLIP (baseline)", "CLIP (baseline)", 1.0),
    ("CLIP, strength 1.25", "CLIP (baseline)", 1.25),
    ("CLIP + adapter", "CLIP + adapter", 1.0),
    ("BERT + adapter", "BERT + adapter", 1.0),
    ("LoRA", "LoRA", 1.0),
]
SAMPLERS = {"DPM-Solver++ 2M": "dpmpp_2m", "DDIM": "ddim", "Euler": "euler", "PNDM": "pndm", "DDPM": "ddpm"}
SWEEP = (1.0, 2.0, 5.0, 7.5, 15.0)
EXAMPLES = [
    "A red cube sitting on top of a blue sphere on a wooden table",
    "A wooden sign that says OPEN hanging on a shop door",
    "A koala holding a cup of tea in a eucalyptus tree",
    "Three green apples in a white ceramic bowl",
    "A watercolor painting of a lighthouse on a cliff at sunset",
    "Two cats sleeping on opposite ends of a couch",
]
INTRO = """# From Words to Worlds
Stable Diffusion v1.5 with a frozen UNet, driven by our own classifier-free guidance loop.
Every image in a row starts from the same noise, so the differences come from the setting alone.
The CLIP score under each image is the OpenCLIP ViT-H/14 measure from our evaluation
(the baseline averages 34.2 on 1,000 unseen COCO prompts and real photos score 31.2 with their own captions)."""


class LiveDemo:
    def __init__(self, bank, scorer=None, log_dir=None):
        self.bank, self.scorer = bank, scorer
        self.log_dir = Path(log_dir) if log_dir else None

    def images(self, prompt, rows, unet, sampler="dpmpp_2m", steps=25, guidance=7.5):
        """rows holds (embedding, strength, seed) per image; all rows share the UNet, sampler, steps and guidance."""
        conds, nulls = [], []
        for kind, alpha, _ in rows:
            cond_model = self.bank.conditioner(kind)
            e, e0 = cond_model.encode([prompt]), cond_model.null()
            conds.append(e0 + alpha * (e - e0))
            nulls.append(e0)
        model = self.bank.diffusion(unet)
        images = model.generate(torch.cat(conds), torch.cat(nulls), sampler, int(steps), float(guidance),
                                seeds=[int(seed) for _, _, seed in rows])
        images, flags = self.bank.safety(images)
        pil = [to_pil(im) for im in images]
        scores = self.scorer.images(pil, [prompt] * len(pil)) if self.scorer else [None] * len(pil)
        return pil, flags, scores

    def compare(self, prompt, seed=42, steps=25, guidance=7.5, sampler="DPM-Solver++ 2M"):
        prompt, start, seed = _check(prompt), time.time(), _seed(seed)
        settings = {"seed": seed, "steps": int(steps), "guidance": float(guidance), "sampler": SAMPLERS.get(sampler, sampler)}
        results = []
        # the frozen-UNet panels go in one batch, LoRA in a second one
        for unet, group in groupby(PANELS, key=lambda p: REPRESENTATIONS[p[1]][1]):
            group = list(group)
            rows = [(REPRESENTATIONS[rep][0], alpha, seed) for _, rep, alpha in group]
            pil, flags, scores = self.images(prompt, rows, unet, settings["sampler"], steps, guidance)
            results += [(im, label, f, sc) for (label, _, _), im, f, sc in zip(group, pil, flags, scores)]
            if len(results) < len(PANELS):
                yield _gallery(results), f"{len(results)} of {len(PANELS)} images, {time.time() - start:.0f} s"
        seconds = time.time() - start
        self._log("compare", prompt, settings, results, seconds)
        note = f"Seed {seed} in every panel, {settings['steps']} steps, w = {settings['guidance']:g}, {seconds:.0f} s"
        yield _gallery(results), _table(results, note)

    def sweep(self, prompt, representation="CLIP (baseline)", seed=42, steps=25, sampler="DPM-Solver++ 2M"):
        prompt, start, seed = _check(prompt), time.time(), _seed(seed)
        kind, unet = REPRESENTATIONS[representation]
        settings = {"representation": representation, "seed": seed, "steps": int(steps), "sampler": SAMPLERS.get(sampler, sampler)}
        results = []
        for w in SWEEP:
            pil, flags, scores = self.images(prompt, [(kind, 1.0, seed)], unet, settings["sampler"], steps, w)
            results.append((pil[0], f"w = {w:g}", flags[0], scores[0]))
            if len(results) < len(SWEEP):
                yield _gallery(results), f"{len(results)} of {len(SWEEP)} images, {time.time() - start:.0f} s"
        seconds = time.time() - start
        self._log("sweep", prompt, settings, results, seconds)
        yield _gallery(results), _table(results, f"{representation}, seed {seed} at every guidance scale, {seconds:.0f} s")

    def explore(self, prompt, representation="CLIP (baseline)", sampler="DPM-Solver++ 2M", steps=25, guidance=7.5,
                alpha=1.0, seed=42, n_images=4):
        prompt, start, seed = _check(prompt), time.time(), _seed(seed)
        kind, unet = REPRESENTATIONS[representation]
        settings = {"representation": representation, "sampler": SAMPLERS.get(sampler, sampler), "steps": int(steps),
                    "guidance": float(guidance), "alpha": float(alpha), "seed": seed}
        seeds = [seed + i for i in range(int(n_images))]
        pil, flags, scores = self.images(prompt, [(kind, float(alpha), s) for s in seeds], unet,
                                         settings["sampler"], steps, guidance)
        results = [(im, f"seed {s}", f, sc) for s, im, f, sc in zip(seeds, pil, flags, scores)]
        seconds = time.time() - start
        self._log("explore", prompt, settings, results, seconds)
        return _gallery(results), _table(results, f"{representation}, {len(results)} images in {seconds:.0f} s")

    def warm_up(self, prompt="A dog running on a beach at sunset"):
        """Loads every model and runs each path once, so the first live request is not slow."""
        log, self.log_dir = self.log_dir, None
        try:
            *_, (items, status) = self.compare(prompt, steps=10)
        finally:
            self.log_dir = log
        return items, status

    def _log(self, tab, prompt, settings, results, seconds):
        if self.log_dir is None:
            return
        try:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder = self.log_dir / "images"
            folder.mkdir(parents=True, exist_ok=True)
            files = []
            for i, (im, *_) in enumerate(results):
                files.append(f"{stamp}_{tab}_{i}.jpg")
                im.save(folder / files[-1], quality=92)
            row = {"time": stamp, "tab": tab, "prompt": prompt, **settings, "labels": [r[1] for r in results],
                   "blocked": [bool(r[2]) for r in results],
                   "clip_score": [None if r[3] is None else round(float(r[3]), 2) for r in results],
                   "files": files, "seconds": round(seconds, 1)}
            with open(self.log_dir / "demo_log.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError as err:
            # a Drive hiccup must not break the live demo
            print("could not log the request:", err)


def _check(prompt):
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Type a prompt first.")
    return prompt


def _seed(seed):
    return 42 if seed is None else int(seed)


def _gallery(results):
    return [(im, f"{label}: blocked by the safety checker" if flagged else label) for im, label, flagged, _ in results]


def _table(results, note):
    """CLIP scores as one markdown row under the images, since gallery captions get cut off."""
    if all(score is None for *_, score in results):
        return note
    cells = ["blocked" if flagged else f"{score:.1f}" for _, _, flagged, score in results]
    head = "| | " + " | ".join(label for _, label, _, _ in results) + " |"
    rule = "|---" * (len(results) + 1) + "|"
    return f"{head}\n{rule}\n| CLIP score | " + " | ".join(cells) + f" |\n\n{note}"


def build_ui(demo, examples=EXAMPLES):
    import gradio as gr

    names = list(REPRESENTATIONS)
    with gr.Blocks(title="From Words to Worlds") as ui:
        gr.Markdown(INTRO)

        with gr.Tab("Compare text representations"):
            with gr.Row():
                prompt = gr.Textbox(label="Prompt", placeholder="Type any prompt and press Enter", lines=1, max_lines=3, scale=5)
                go = gr.Button("Generate", variant="primary", scale=1)
            with gr.Row():
                seed = gr.Number(value=42, precision=0, label="Seed")
                guidance = gr.Slider(1, 15, value=7.5, step=0.5, label="Guidance scale w")
                steps = gr.Slider(10, 50, value=25, step=1, label="Steps")
                sampler = gr.Dropdown(list(SAMPLERS), value="DPM-Solver++ 2M", label="Sampler")
            gallery = gr.Gallery(label="Same prompt and seed in every panel", columns=5, height="auto",
                                 object_fit="contain")
            status = gr.Markdown()
            inputs = [prompt, seed, steps, guidance, sampler]
            go.click(demo.compare, inputs, [gallery, status])
            prompt.submit(demo.compare, inputs, [gallery, status])
            gr.Examples(examples, [prompt])

        with gr.Tab("Guidance sweep"):
            with gr.Row():
                s_prompt = gr.Textbox(label="Prompt", placeholder="Type any prompt and press Enter", lines=1, max_lines=3, scale=5)
                s_go = gr.Button("Sweep w", variant="primary", scale=1)
            with gr.Row():
                s_rep = gr.Dropdown(names, value=names[0], label="Text representation")
                s_seed = gr.Number(value=42, precision=0, label="Seed")
                s_steps = gr.Slider(10, 50, value=25, step=1, label="Steps")
                s_sampler = gr.Dropdown(list(SAMPLERS), value="DPM-Solver++ 2M", label="Sampler")
            s_gallery = gr.Gallery(label="Guidance scale w = 1, 2, 5, 7.5, 15", columns=5, height="auto",
                                   object_fit="contain")
            s_status = gr.Markdown()
            s_inputs = [s_prompt, s_rep, s_seed, s_steps, s_sampler]
            s_go.click(demo.sweep, s_inputs, [s_gallery, s_status])
            s_prompt.submit(demo.sweep, s_inputs, [s_gallery, s_status])
            gr.Examples(examples, [s_prompt])

        with gr.Tab("Explore settings"):
            with gr.Row():
                e_prompt = gr.Textbox(label="Prompt", placeholder="Type any prompt and press Enter", lines=1, max_lines=3, scale=5)
                e_go = gr.Button("Generate", variant="primary", scale=1)
            with gr.Row():
                e_rep = gr.Dropdown(names, value=names[0], label="Text representation")
                e_sampler = gr.Dropdown(list(SAMPLERS), value="DPM-Solver++ 2M", label="Sampler")
                e_steps = gr.Slider(10, 100, value=25, step=1, label="Steps")
            with gr.Row():
                e_guidance = gr.Slider(1, 15, value=7.5, step=0.5, label="Guidance scale w")
                e_alpha = gr.Slider(0.25, 1.5, value=1.0, step=0.05, label="Conditioning strength")
                e_seed = gr.Number(value=42, precision=0, label="First seed")
                e_n = gr.Slider(1, 4, value=4, step=1, label="Images (one seed each)")
            e_gallery = gr.Gallery(label="Consecutive seeds", columns=4, height="auto", object_fit="contain")
            e_status = gr.Markdown()
            e_inputs = [e_prompt, e_rep, e_sampler, e_steps, e_guidance, e_alpha, e_seed, e_n]
            e_go.click(demo.explore, e_inputs, [e_gallery, e_status])
            e_prompt.submit(demo.explore, e_inputs, [e_gallery, e_status])
            gr.Examples(examples, [e_prompt])
    return ui
