import inspect

import torch
from diffusers import (AutoencoderKL, DDIMScheduler, DDPMScheduler, DPMSolverMultistepScheduler,
                       EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, PNDMScheduler,
                       UNet2DConditionModel)
from diffusers.utils.torch_utils import randn_tensor

from .config import SD_MODEL

SCHEDULERS = {
    "ddpm": DDPMScheduler,
    "ddim": DDIMScheduler,
    "pndm": PNDMScheduler,
    "euler": EulerDiscreteScheduler,
    "euler_a": EulerAncestralDiscreteScheduler,
    "dpmpp_2m": DPMSolverMultistepScheduler,
}
KARRAS_OK = {"dpmpp_2m", "euler"}


def load_unet(model_id=SD_MODEL, device="cuda", dtype=torch.float16):
    variant = "fp16" if dtype == torch.float16 else None
    return UNet2DConditionModel.from_pretrained(
        model_id, subfolder="unet", torch_dtype=dtype, variant=variant).to(device).eval()


def load_vae(model_id=SD_MODEL, device="cuda", dtype=torch.float16):
    variant = "fp16" if dtype == torch.float16 else None
    return AutoencoderKL.from_pretrained(
        model_id, subfolder="vae", torch_dtype=dtype, variant=variant).to(device).eval()


class LatentDiffusion:
    """Stable Diffusion v1.5 UNet and VAE driven by our own classifier-free guidance loop.

    The text encoder is kept outside, so any [B,77,768] conditioning can be fed in.
    """

    def __init__(self, model_id=SD_MODEL, device="cuda", dtype=torch.float16, unet=None, vae=None):
        self.unet = unet if unet is not None else load_unet(model_id, device, dtype)
        self.vae = vae if vae is not None else load_vae(model_id, device, dtype)
        self.scheduler_config = DDIMScheduler.load_config(model_id, subfolder="scheduler")
        self.vae_scale = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.device, self.dtype = torch.device(device), dtype

    def make_scheduler(self, name="dpmpp_2m", spacing=None, karras=False):
        """spacing is the timestep spacing (linspace, leading or trailing); the training betas are never changed."""
        overrides = {}
        if spacing:
            overrides["timestep_spacing"] = spacing
        if karras:
            if name not in KARRAS_OK:
                raise ValueError(f"{name} has no Karras sigma option")
            overrides["use_karras_sigmas"] = True
        return SCHEDULERS[name].from_config(self.scheduler_config, **overrides)

    @torch.no_grad()
    def decode(self, latents, chunk=2):
        out = []
        for i in range(0, len(latents), chunk):
            x = self.vae.decode(latents[i:i + chunk] / self.vae.config.scaling_factor).sample
            out.append((x.float() / 2 + 0.5).clamp(0, 1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def generate(self, cond, uncond, scheduler="dpmpp_2m", steps=25, guidance=7.5, seed=0, *,
                 seeds=None, alpha=1.0, spacing=None, karras=False, height=512, width=512,
                 generator=None, output="images"):
        """Images in [0,1] as a [B,3,H,W] float tensor on the CPU, or the final latents with output="latents".

        cond is [B,77,768] and uncond the [1,77,768] empty prompt state. Every prompt gets its own CPU
        generator (seeds, or seed + index), so a prompt's noise does not depend on the batch it is in.
        alpha scales the conditioning towards or away from the empty prompt: c = e0 + alpha (e - e0).
        """
        sched = self.make_scheduler(scheduler, spacing, karras) if isinstance(scheduler, str) else scheduler
        b = cond.shape[0]
        cond = cond.to(self.device, self.dtype)
        uncond = uncond.to(self.device, self.dtype).expand(b, -1, -1)
        if alpha != 1.0:
            cond = uncond + alpha * (cond - uncond)
        context = torch.cat([uncond, cond])
        if generator is None:
            seeds = seeds if seeds is not None else [seed + i for i in range(b)]
            generator = [torch.Generator("cpu").manual_seed(int(s)) for s in seeds]

        shape = (b, self.unet.config.in_channels, height // self.vae_scale, width // self.vae_scale)
        latents = randn_tensor(shape, generator=generator, device=self.device, dtype=self.dtype)
        sched.set_timesteps(steps, device=self.device)
        latents = latents * sched.init_noise_sigma
        step_kwargs = {"generator": generator} if "generator" in inspect.signature(sched.step).parameters else {}

        for t in sched.timesteps:
            if guidance == 1.0:
                eps = self.unet(sched.scale_model_input(latents, t), t, encoder_hidden_states=cond).sample
            else:
                x = sched.scale_model_input(torch.cat([latents] * 2), t)
                eps_uncond, eps_cond = self.unet(x, t, encoder_hidden_states=context).sample.chunk(2)
                eps = eps_uncond + guidance * (eps_cond - eps_uncond)
            latents = sched.step(eps, t, latents, **step_kwargs).prev_sample

        if output == "latents":
            return latents.float().cpu()
        return self.decode(latents)
