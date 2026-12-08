"""PyTorch attention for the Wan sequence and CLIP layouts."""

import torch
from torch import nn
from torch.nn import functional as F


def flash_attention(q, k, v, k_lens=None, *, causal=False):
    mask = (
        None
        if k_lens is None
        else torch.arange(k.shape[1], device=k.device)[None, None, None, :]
        < k_lens[:, None, None, None]
    )
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, is_causal=causal
    ).transpose(1, 2)


class AttentionModule(nn.Module):
    def __init__(self, num_heads, head_dim, causal=False):
        super().__init__()
        self.causal = causal

    def forward(self, q, k, v):
        return flash_attention(q, k, v, causal=self.causal)


def image_attention(q, k, v, num_heads, compatibility_mode=True):
    return flash_attention(*(x.unflatten(-1, (num_heads, -1)) for x in (q, k, v))).flatten(2)
