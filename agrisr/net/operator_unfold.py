"""CLIP attention transport and native-resolution feature geometry."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x))


class OperatorCLIPBlock(nn.Module):
    """Change internal Q/K and expose the *same* attention for RGB transport."""

    def __init__(self, block, width, rank):
        super().__init__()
        self.base = block
        self.query_delta = LowRank(width, rank)
        self.key_delta = LowRank(width, rank)

    def forward(self, x, qkv_delta=None):
        u = self.base.ln_1(x)
        q, k, v = F.linear(u, self.base.attn.in_proj_weight, self.base.attn.in_proj_bias).chunk(
            3, dim=-1
        )
        q, k = q + self.query_delta(u), k + self.key_delta(u)
        if qkv_delta is not None:
            dq, dk, dv = qkv_delta(u).chunk(3, dim=-1)
            q, k, v = q + dq, k + dk, v + dv
        b, n, c = q.shape
        heads = self.base.attn.num_heads

        def split(t):
            return t.reshape(b, n, heads, c // heads).transpose(1, 2)

        scores = (split(q) @ split(k).transpose(-2, -1) / math.sqrt(c // heads)).softmax(-1)
        output = (scores @ split(v)).transpose(1, 2).reshape(b, n, c)
        x = x + self.base.ls_1(self.base.attn.out_proj(output))
        x = x + self.base.ls_2(self.base.mlp(self.base.ln_2(x)))
        # Discard CLS interactions and renormalize patch-to-patch weights.
        transport = scores[:, :, 1:, 1:].mean(1)
        transport = transport / transport.sum(-1, keepdim=True).clamp_min(1e-8)
        return x, transport


def native_condition_views(image, patch=128):
    """Keep degradation scale using corner and center views in native pixels."""
    h, w = image.shape[-2:]
    if h < patch or w < patch:
        image = F.pad(image, (0, max(0, patch - w), 0, max(0, patch - h)), mode="replicate")
    h, w = image.shape[-2:]
    positions = list(
        dict.fromkeys(
            (
                (0, 0),
                (0, w - patch),
                (h - patch, 0),
                (h - patch, w - patch),
                ((h - patch) // 2, (w - patch) // 2),
            )
        )
    )
    views = torch.stack([image[..., i : i + patch, j : j + patch] for i, j in positions], dim=1)
    return views.flatten(0, 1), len(positions)


def merge_condition_fields(fields, positions, size):
    """Blend local scalar fields; overlap weights sum to one at every pixel."""
    batch, count, channels, patch, _ = fields.shape
    h, w = size
    window = torch.hann_window(
        patch, periodic=False, device=fields.device, dtype=fields.dtype
    ).clamp_min(0.05)
    window = (window[:, None] * window[None, :])[None, None]
    out = fields.new_zeros(batch, channels, h, w)
    normalizer = fields.new_zeros(1, 1, h, w)
    for k, (i, j) in enumerate(positions):
        out[..., i : i + patch, j : j + patch] = (
            out[..., i : i + patch, j : j + patch] + fields[:, k] * window
        )
        normalizer[..., i : i + patch, j : j + patch] += window
    return out / normalizer


def pool_rgb(x, grid):
    """Disjoint block sums / sqrt(block area), a norm<=1 linear analysis map."""
    h, w = x.shape[-2:]
    kh, kw = math.ceil(h / grid), math.ceil(w / grid)
    x = F.pad(x, (0, grid * kw - w, 0, grid * kh - h))
    return F.avg_pool2d(x, (kh, kw), stride=(kh, kw)) * math.sqrt(kh * kw)


def unpool_rgb(x, size):
    grid = x.shape[-1]
    h, w = size
    kh, kw = math.ceil(h / grid), math.ceil(w / grid)
    return (x.repeat_interleave(kh, -2).repeat_interleave(kw, -1) / math.sqrt(kh * kw))[..., :h, :w]
