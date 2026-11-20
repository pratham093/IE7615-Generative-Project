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
def validate_loop(prompts, seeds, n_baseline=20, n_option=2, steps=25, guidance=7.5, device="cuda", batch=4,
                  match_null=True):
    """Final latents and decoded pixels of our loop against diffusers' StableDiffusionPipeline in fp32,
    same modules and seeds.

    The pipeline encodes the empty prompt once per prompt in the batch. With match_null the loop gets
    its empty prompt state encoded the same way; otherwise it uses one state encoded at batch size 1,
    as generation does. The two differ only by fp32 rounding in the text encoder, which guided
    sampling amplifies, so match_null=False measures that sensitivity rather than the loop.
    The baseline sampler is checked on n_baseline prompts, every other option on n_option.
    """
    text = ClipTextEncoder(device=device, dtype=torch.float32)
    ld = LatentDiffusion(device=device, dtype=torch.float32)
    pipe = StableDiffusionPipeline(vae=ld.vae, text_encoder=text.model, tokenizer=text.tokenizer, unet=ld.unet,
                                   scheduler=ld.make_scheduler("dpmpp_2m"), safety_checker=None,
                                   feature_extractor=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    single_null, _ = text.states([""])
    rows = []
    for opt, n in [(BASELINE_CHECK, n_baseline)] + [(o, n_option) for o in OPTION_CHECKS]:
        for i in range(0, n, batch):
            ps, ss = prompts[i:min(i + batch, n)], seeds[i:min(i + batch, n)]
            cond, _ = text.states(ps)
            null = text.states([""] * len(ps))[0] if match_null else single_null
            ours = ld.generate(cond, null, opt["sampler"], steps, guidance, seeds=ss, spacing=opt["spacing"],
                               karras=opt["karras"], output="latents")
            pipe.scheduler = ld.make_scheduler(opt["sampler"], opt["spacing"], opt["karras"])
            ref = pipe(prompt=ps, num_inference_steps=steps, guidance_scale=guidance, output_type="latent",
                       generator=[torch.Generator("cpu").manual_seed(int(s)) for s in ss]).images.float().cpu()
            px_ours = ld.decode(ours.to(device)) * 255
            px_ref = ld.decode(ref.to(device)) * 255
            for k, p in enumerate(ps):
                rows.append({**opt, "prompt": p, "seed": ss[k], "match_null": match_null,
                             "max_abs_latent_diff": (ours[k] - ref[k]).abs().max().item(),
                             "latent_abs_mean": ref[k].abs().mean().item(),
                             "max_abs_pixel_diff": (px_ours[k] - px_ref[k]).abs().max().item()})
    del pipe, ld, text
    torch.cuda.empty_cache()
    return rows
