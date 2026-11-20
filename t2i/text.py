import torch
from transformers import AutoModel, AutoTokenizer, CLIPTextModel, CLIPTokenizer

from .config import BERT_MODEL, MAX_TOKENS, SD_MODEL


def text_tower(model):
    """Before transformers 5, CLIPTextModel wrapped a CLIPTextTransformer in .text_model; since 5 it is the transformer."""
    return getattr(model, "text_model", model)


class ClipTextEncoder:
    """The CLIP ViT-L/14 text tower that Stable Diffusion v1.5 was trained with.

    encode() returns the 77 x 768 token states the UNet reads through cross-attention,
    plus the pooled end-of-text state. layer="penultimate" takes the second to last
    layer and applies the final layer norm, the same as clip_skip=1 in diffusers.
    """

    def __init__(self, model_id=SD_MODEL, device="cuda", dtype=torch.float16):
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.model = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
        self.model.to(device=device, dtype=dtype).eval()
        self.device = device

    def tokenize(self, prompts):
        return self.tokenizer(list(prompts), padding="max_length", max_length=MAX_TOKENS,
                              truncation=True, return_tensors="pt")

    @torch.no_grad()
    def encode(self, prompts, layer="last", batch_size=64):
        states, pooled = [], []
        for i in range(0, len(prompts), batch_size):
            ids = self.tokenize(prompts[i:i + batch_size]).input_ids.to(self.device)
            out = self.model(input_ids=ids, output_hidden_states=layer != "last")
            if layer == "last":
                h = out.last_hidden_state
            else:
                h = text_tower(self.model).final_layer_norm(out.hidden_states[-2])
            states.append(h.cpu())
            pooled.append(out.pooler_output.cpu())
        return torch.cat(states), torch.cat(pooled)

    @torch.no_grad()
    def states(self, prompts, layer="last"):
        """Token states [B,77,768] and the attention mask, left on the GPU, for adapters and training."""
        tok = self.tokenize(prompts)
        out = self.model(input_ids=tok.input_ids.to(self.device), output_hidden_states=layer != "last")
        if layer == "last":
            h = out.last_hidden_state
        else:
            h = text_tower(self.model).final_layer_norm(out.hidden_states[-2])
        return h, tok.attention_mask.to(self.device)


class BertTextEncoder:
    """bert-base-uncased padded to the same 77 positions. Its 768-d states match the UNet's
    cross-attention width, but the UNet was never trained on them."""

    def __init__(self, name=BERT_MODEL, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device=device, dtype=dtype).eval()
        self.device = device

    def tokenize(self, prompts):
        return self.tokenizer(list(prompts), padding="max_length", max_length=MAX_TOKENS,
                              truncation=True, return_tensors="pt")

    @torch.no_grad()
    def encode(self, prompts, batch_size=64):
        """Returns token states [N,77,768], the [CLS] state and the masked mean over real tokens."""
        states, cls, mean = [], [], []
        for i in range(0, len(prompts), batch_size):
            tok = self.tokenize(prompts[i:i + batch_size]).to(self.device)
            h = self.model(**tok).last_hidden_state
            mask = tok.attention_mask.unsqueeze(-1).to(h.dtype)
            states.append(h.cpu())
            cls.append(h[:, 0].cpu())
            mean.append(((h * mask).sum(1) / mask.sum(1)).cpu())
        return torch.cat(states), torch.cat(cls), torch.cat(mean)

    @torch.no_grad()
    def states(self, prompts):
        """Token states [B,77,768] and the attention mask, left on the GPU, for adapters and training."""
        tok = self.tokenize(prompts).to(self.device)
        return self.model(**tok).last_hidden_state, tok.attention_mask


def build_eval_cache(prompts, image_ids, clip_encoder, path):
    """Save the conditioning for the eval prompts so later sweeps skip the text encoder."""
    last, pooled = clip_encoder.encode(prompts, layer="last")
    penult, _ = clip_encoder.encode(prompts, layer="penultimate")
    null_last, _ = clip_encoder.encode([""], layer="last")
    null_penult, _ = clip_encoder.encode([""], layer="penultimate")
    cache = {
        "image_id": list(image_ids),
        "prompt": list(prompts),
        "clip_last": last.half(),
        "clip_penultimate": penult.half(),
        "clip_pooled": pooled.half(),
        "null_last": null_last.half(),
        "null_penultimate": null_penult.half(),
    }
    torch.save(cache, path)
    return cache
