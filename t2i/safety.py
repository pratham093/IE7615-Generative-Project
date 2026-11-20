import torch
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from transformers import CLIPImageProcessor

from .config import SD_MODEL
from .utils import to_pil


class SafetyFilter:
    """The Stable Diffusion v1.5 safety checker, applied to every generated image as the reference pipeline does.

    Flagged images are replaced by black images and reported, never silently dropped.
    """

    def __init__(self, model_id=SD_MODEL, device="cuda", dtype=torch.float16):
        model, info = StableDiffusionSafetyChecker.from_pretrained(
            model_id, subfolder="safety_checker", output_loading_info=True)
        if info["missing_keys"]:
            raise RuntimeError(f"safety checker weights did not load: {sorted(info['missing_keys'])[:5]}")
        self.model = model.to(device=device, dtype=dtype).eval()
        self.processor = CLIPImageProcessor.from_pretrained(model_id, subfolder="feature_extractor")
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def __call__(self, images):
        """images: [B,3,H,W] in [0,1] on the CPU. Returns the images with flagged ones blacked out, and the flags."""
        pixels = self.processor([to_pil(im) for im in images], return_tensors="pt").pixel_values
        checked, flags = self.model(images=images.clone(), clip_input=pixels.to(self.device, self.dtype))
        return checked, [bool(f) for f in flags]
