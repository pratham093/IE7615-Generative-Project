import inspect

import torch
from diffusers import (AutoencoderKL, DDIMScheduler, DDPMScheduler, DPMSolverMultistepScheduler,
                       EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, PNDMScheduler,
                       UNet2DConditionModel)

from .config import SD_MODEL

SCHEDULERS = {
    "ddpm": DDPMScheduler,
    "ddim": DDIMScheduler,
    "pndm": PNDMScheduler,
    "euler": EulerDiscreteScheduler,
    "euler_a": EulerAncestralDiscreteScheduler,
    "dpmpp_2m": DPMSolverMultistepScheduler,
}


def load_vae(model_id=SD_MODEL, device="cuda", dtype=torch.float16):
    variant = "fp16" if dtype == torch.float16 else None
    return AutoencoderKL.from_pretrained(
        model_id, subfolder="vae", torch_dtype=dtype, variant=variant).to(device).eval()


class LatentDiffusion:
    """Stable Diffusion v1.5 UNet and VAE driven by our own classifier-free guidance loop.

    The text encoder is kept outside, so any [B,77,768] conditioning can be fed in.
    """

    def __init__(self, model_id=SD_MODEL, device="cuda", dtype=torch.float16):
        variant = "fp16" if dtype == torch.float16 else None
        self.unet = UNet2DConditionModel.from_pretrained(
            model_id, subfolder="unet", torch_dtype=dtype, variant=variant).to(device).eval()
        self.vae = load_vae(model_id, device, dtype)
        self.scheduler_config = DDIMScheduler.load_config(model_id, subfolder="scheduler")
        self.vae_scale = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.device, self.dtype = device, dtype

    def make_scheduler(self, name="ddim", **overrides):
        return SCHEDULERS[name].from_config(self.scheduler_config, **overrides)

    @torch.no_grad()
    def generate(self, cond, uncond, scheduler="ddim", steps=50, guidance=7.5, seed=0,
                 height=512, width=512, generator=None):
        """Images in [0,1] as a [B,3,H,W] float tensor on the CPU.

        cond is [B,77,768], uncond is the [1,77,768] empty prompt state. Noise is drawn
        on the CPU so the same seed gives the same start on any GPU.
        """
        sched = self.make_scheduler(scheduler) if isinstance(scheduler, str) else scheduler
        b = cond.shape[0]
        cond = cond.to(self.device, self.dtype)
        uncond = uncond.to(self.device, self.dtype).expand(b, -1, -1)
        context = torch.cat([uncond, cond])
        if generator is None:
            generator = torch.Generator("cpu").manual_seed(seed)

        shape = (b, self.unet.config.in_channels, height // self.vae_scale, width // self.vae_scale)
        latents = torch.randn(shape, generator=generator, dtype=self.dtype).to(self.device)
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

        images = self.vae.decode(latents / self.vae.config.scaling_factor).sample
        return (images.float() / 2 + 0.5).clamp(0, 1).cpu()
