import torch
from torch import nn


class TextAdapter(nn.Module):
    """Maps frozen encoder token states [B,77,768] to the conditioning the UNet reads.

    Two pre-norm Transformer layers and a final LayerNorm. Padding positions are masked as keys,
    so every output position, padding included, is built from the real tokens. The final LayerNorm
    starts at the per-channel mean and std of the CLIP states the UNet was trained on, so the first
    steps already feed the UNet inputs at the scale it expects.
    """

    def __init__(self, dim=768, layers=2, heads=12, ff=3072, dropout=0.0):
        super().__init__()
        block = nn.TransformerEncoderLayer(dim, heads, ff, dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, states, mask=None):
        pad = None if mask is None else mask == 0
        return self.norm(self.blocks(states, src_key_padding_mask=pad))

    @torch.no_grad()
    def init_output_stats(self, mean, std):
        self.norm.bias.copy_(mean)
        self.norm.weight.copy_(std)


@torch.no_grad()
def clip_channel_stats(clip_encoder, prompts, batch_size=64):
    """Per-channel mean and std of CLIP final-layer states over all 77 positions of the given prompts."""
    total, sq, n = 0.0, 0.0, 0
    for i in range(0, len(prompts), batch_size):
        h, _ = clip_encoder.states(prompts[i:i + batch_size])
        h = h.float().reshape(-1, h.shape[-1])
        total = total + h.sum(0)
        sq = sq + (h ** 2).sum(0)
        n += h.shape[0]
    mean = total / n
    return mean.cpu(), (sq / n - mean ** 2).clamp_min(1e-8).sqrt().cpu()
