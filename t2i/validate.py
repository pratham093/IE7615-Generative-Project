import torch
from diffusers import StableDiffusionPipeline

from .diffusion import LatentDiffusion
from .text import ClipTextEncoder

BASELINE_CHECK = {"sampler": "dpmpp_2m", "spacing": None, "karras": False}
OPTION_CHECKS = [
    {"sampler": "ddpm", "spacing": None, "karras": False},
    {"sampler": "ddim", "spacing": None, "karras": False},
    {"sampler": "pndm", "spacing": None, "karras": False},
    {"sampler": "euler", "spacing": None, "karras": False},
    {"sampler": "dpmpp_2m", "spacing": "leading", "karras": False},
    {"sampler": "dpmpp_2m", "spacing": "trailing", "karras": False},
    {"sampler": "dpmpp_2m", "spacing": None, "karras": True},
]


@torch.no_grad()
def validate_loop(prompts, seeds, n_baseline=20, n_option=2, steps=25, guidance=7.5, device="cuda", batch=4):
    """Final latents of our loop against diffusers' StableDiffusionPipeline in fp32, same modules and seeds.

    The baseline sampler is checked on n_baseline prompts, every other sampler and schedule option on n_option.
    Returns one row per prompt and option with the largest absolute latent difference.
    """
    text = ClipTextEncoder(device=device, dtype=torch.float32)
    ld = LatentDiffusion(device=device, dtype=torch.float32)
    pipe = StableDiffusionPipeline(vae=ld.vae, text_encoder=text.model, tokenizer=text.tokenizer, unet=ld.unet,
                                   scheduler=ld.make_scheduler("dpmpp_2m"), safety_checker=None,
                                   feature_extractor=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    null, _ = text.states([""])
    rows = []
    for opt, n in [(BASELINE_CHECK, n_baseline)] + [(o, n_option) for o in OPTION_CHECKS]:
        for i in range(0, n, batch):
            ps, ss = prompts[i:min(i + batch, n)], seeds[i:min(i + batch, n)]
            cond, _ = text.states(ps)
            ours = ld.generate(cond, null, opt["sampler"], steps, guidance, seeds=ss, spacing=opt["spacing"],
                               karras=opt["karras"], output="latents")
            pipe.scheduler = ld.make_scheduler(opt["sampler"], opt["spacing"], opt["karras"])
            ref = pipe(prompt=ps, num_inference_steps=steps, guidance_scale=guidance, output_type="latent",
                       generator=[torch.Generator("cpu").manual_seed(int(s)) for s in ss]).images.float().cpu()
            for k, p in enumerate(ps):
                rows.append({**opt, "prompt": p, "seed": ss[k],
                             "max_abs_latent_diff": (ours[k] - ref[k]).abs().max().item(),
                             "latent_abs_mean": ref[k].abs().mean().item()})
    del pipe, ld, text
    torch.cuda.empty_cache()
    return rows
