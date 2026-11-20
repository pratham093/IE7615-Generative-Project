from pathlib import Path

import torch
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict

from .adapter import TextAdapter
from .diffusion import LatentDiffusion
from .safety import SafetyFilter
from .text import BertTextEncoder, ClipTextEncoder

EMBEDDINGS = ("clip_last", "clip_penultimate", "clip_adapter", "bert_adapter")
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0"]


def lora_config(rank=8):
    return LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS)


class Conditioner:
    """Prompts to the [B,77,768] tensor the UNet reads, for one embedding choice."""

    def __init__(self, kind, encoder, adapter=None, dtype=torch.float16):
        self.kind, self.encoder, self.adapter, self.dtype = kind, encoder, adapter, dtype

    @torch.no_grad()
    def encode(self, prompts):
        if self.kind == "bert_adapter":
            h, mask = self.encoder.states(prompts)
        else:
            layer = "penultimate" if self.kind == "clip_penultimate" else "last"
            h, mask = self.encoder.states(prompts, layer=layer)
        if self.adapter is not None:
            h = self.adapter(h.float(), mask)
        return h.to(self.dtype)

    def null(self):
        return self.encode([""])


class ModelBank:
    """Loads each model once per session and hands out conditioners, the UNet (with or without LoRA) and the safety filter."""

    def __init__(self, store, device="cuda", dtype=torch.float16):
        self.store, self.device, self.dtype = Path(store), device, dtype
        self._clip = self._bert = self._diffusion = self._safety = None
        self._conditioners = {}
        self._lora_loaded = False

    @property
    def clip(self):
        if self._clip is None:
            self._clip = ClipTextEncoder(device=self.device, dtype=self.dtype)
        return self._clip

    @property
    def bert(self):
        if self._bert is None:
            self._bert = BertTextEncoder(device=self.device, dtype=self.dtype)
        return self._bert

    @property
    def safety(self):
        if self._safety is None:
            self._safety = SafetyFilter(device=self.device, dtype=self.dtype)
        return self._safety

    def trained(self, variant):
        path = self.store / "train" / variant / "final.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: train {variant} first (notebook 04 or scripts/train.py)")
        return torch.load(path, map_location="cpu")

    def conditioner(self, kind):
        if kind not in self._conditioners:
            if kind in ("clip_adapter", "bert_adapter"):
                adapter = TextAdapter().to(self.device).eval()
                adapter.load_state_dict(self.trained(kind)["weights"])
                encoder = self.bert if kind == "bert_adapter" else self.clip
                self._conditioners[kind] = Conditioner(kind, encoder, adapter, self.dtype)
            elif kind in EMBEDDINGS:
                self._conditioners[kind] = Conditioner(kind, self.clip, None, self.dtype)
            else:
                raise ValueError(f"unknown embedding {kind}")
        return self._conditioners[kind]

    def diffusion(self, unet="frozen"):
        if self._diffusion is None:
            self._diffusion = LatentDiffusion(device=self.device, dtype=self.dtype)
        model = self._diffusion
        if unet == "lora":
            if not self._lora_loaded:
                ckpt = self.trained("lora")
                model.unet.add_adapter(lora_config(ckpt["config"]["lora_rank"]))
                result = set_peft_model_state_dict(model.unet, ckpt["weights"])
                if result.unexpected_keys:
                    raise RuntimeError(f"LoRA weights did not match the UNet: {result.unexpected_keys[:5]}")
                model.unet.to(self.dtype)
                self._lora_loaded = True
            model.unet.enable_adapters()
        elif unet == "frozen":
            if self._lora_loaded:
                model.unet.disable_adapters()
        else:
            raise ValueError(f"unknown unet {unet}")
        return model
