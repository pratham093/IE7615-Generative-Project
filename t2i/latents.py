from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor


def to_model_range(image):
    """PIL image to a [3,H,W] tensor in [-1, 1], the range the Stable Diffusion VAE was trained on."""
    return to_tensor(image.convert("RGB")) * 2 - 1


@torch.no_grad()
def encode_images(vae, files, batch_size=8):
    """Posterior mean and std of the VAE latent of each image, [N,4,H/8,W/8] in half precision on the CPU.

    The latents are not multiplied by vae.config.scaling_factor; training does that.
    """
    means, stds = [], []
    for i in range(0, len(files), batch_size):
        x = torch.stack([to_model_range(Image.open(f)) for f in files[i:i + batch_size]])
        dist = vae.encode(x.to(vae.device, vae.dtype)).latent_dist
        means.append(dist.mean.half().cpu())
        stds.append(dist.std.half().cpu())
    return torch.cat(means), torch.cat(stds)


@torch.no_grad()
def decode_latents(vae, latents, batch_size=2):
    out = []
    for i in range(0, len(latents), batch_size):
        x = vae.decode(latents[i:i + batch_size].to(vae.device, vae.dtype)).sample
        out.append((x.float() / 2 + 0.5).clamp(0, 1).cpu())
    return torch.cat(out)


def psnr(a, b):
    """Peak signal to noise ratio in dB per image, for [N,3,H,W] tensors in [0, 1]."""
    mse = ((a - b) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1 / mse.clamp_min(1e-10))


def reconstruction_psnr(vae, means, files, batch_size=2):
    scores = []
    for i in range(0, len(files), batch_size):
        recon = decode_latents(vae, means[i:i + batch_size], batch_size)
        real = torch.stack([to_tensor(Image.open(f).convert("RGB")) for f in files[i:i + batch_size]])
        scores.append(psnr(recon, real))
    return torch.cat(scores)


def build_latent_cache(rows, data_dir, vae, path, batch_size=8):
    files = [Path(data_dir) / r["file"] for r in rows]
    mean, std = encode_images(vae, files, batch_size)
    cache = {"image_id": [r["image_id"] for r in rows], "mean": mean, "std": std,
             "scaling_factor": float(vae.config.scaling_factor)}
    torch.save(cache, path)
    return cache
