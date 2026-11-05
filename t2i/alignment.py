import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
from transformers import CLIPModel, CLIPTokenizer

from .config import CLIP_MODEL, MAX_TOKENS

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ClipScorer:
    """CLIP image and text towers projected into the shared space, used for filtering and retrieval."""

    def __init__(self, name=CLIP_MODEL, device="cuda", dtype=torch.float16):
        self.model = CLIPModel.from_pretrained(name).to(device=device, dtype=dtype).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(name)
        self.device, self.dtype = device, dtype
        size = self.model.config.vision_config.image_size
        self.transform = T.Compose([
            T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(CLIP_MEAN, CLIP_STD),
        ])

    def _load(self, image):
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        return self.transform(image.convert("RGB"))

    @torch.no_grad()
    def image_features(self, images, batch_size=64):
        feats = []
        for i in range(0, len(images), batch_size):
            pixels = torch.stack([self._load(im) for im in images[i:i + batch_size]])
            out = self.model.vision_model(pixel_values=pixels.to(self.device, self.dtype))
            feats.append(self.model.visual_projection(out.pooler_output).float().cpu())
        return F.normalize(torch.cat(feats), dim=-1)

    @torch.no_grad()
    def text_features(self, texts, batch_size=256):
        feats = []
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                 max_length=MAX_TOKENS, return_tensors="pt").to(self.device)
            out = self.model.text_model(input_ids=tok.input_ids, attention_mask=tok.attention_mask)
            feats.append(self.model.text_projection(out.pooler_output).float().cpu())
        return F.normalize(torch.cat(feats), dim=-1)

    def token_counts(self, texts):
        """Token count including the start and end tokens, without truncation."""
        return [len(ids) for ids in self.tokenizer(list(texts), truncation=False)["input_ids"]]


def recall_at_k(sim, ks=(1, 5, 10)):
    """sim[i, j] = similarity of query i and item j, where item i is the match of query i."""
    target = sim.diag().unsqueeze(1)
    rank = (sim > target).sum(dim=1)
    return {k: (rank < k).float().mean().item() for k in ks}
