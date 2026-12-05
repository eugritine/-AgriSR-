"""Observation-independent spatial self-similarity residual for PMM features."""

import torch
from torch import nn
from torch.nn import functional as F


class OverlapSpatialPrior(nn.Module):
    """Query windows attend a larger overlapping key/value neighborhood.

    Padding keys are masked, and windows are chunked to bound inference memory.
    Zero residual projections preserve the pretrained PMM at initialization.
    """

    def __init__(self, channels, window=16, halo=4, chunk=256, heads=None, residual_scale=1.0):
        super().__init__()
        if window < 1 or halo < 0 or chunk < 1:
            raise ValueError("Invalid window settings.")
        if not 0 < residual_scale <= 1:
            raise ValueError("Residual scale must lie in(0,1].")
        self.residual_scale = residual_scale
        self.window = window
        self.halo = halo
        self.chunk = chunk
        self.heads = heads or max(1, channels // 48)
        if channels % self.heads:
            raise ValueError("Channels must divide attention heads.")
        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 1), nn.GELU(), nn.Conv2d(2 * channels, channels, 1)
        )
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def attend(self, x):
        batch, channels, height, width = x.shape
        w = self.window
        halo = self.halo
        key_size = w + 2 * halo
        ph, pw = (-height) % w, (-width) % w
        hp, wp = height + ph, width + pw
        nh, nw = hp // w, wp // w
        dim = channels // self.heads
        padded = F.pad(x, (0, pw, 0, ph))
        q, k, v = self.qkv(padded).chunk(3, 1)
        q = (
            q.reshape(batch, self.heads, dim, nh, w, nw, w)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(batch * nh * nw, self.heads, w * w, dim)
        )

        def neighborhoods(value):
            value = F.unfold(value, kernel_size=key_size, stride=w, padding=halo)
            return (
                value.reshape(batch, self.heads, dim, key_size * key_size, nh * nw)
                .permute(0, 4, 1, 3, 2)
                .reshape(batch * nh * nw, self.heads, key_size * key_size, dim)
            )

        k, v = neighborhoods(k), neighborhoods(v)
        valid = F.pad(x.new_ones(1, 1, height, width), (0, pw, 0, ph))
        valid = F.unfold(valid, kernel_size=key_size, stride=w, padding=halo).transpose(1, 2).bool()
        valid = valid.expand(batch, -1, -1).reshape(batch * nh * nw, key_size * key_size)
        parts = []
        for start in range(0, q.shape[0], self.chunk):
            end = start + self.chunk
            parts.append(
                F.scaled_dot_product_attention(
                    q[start:end],
                    k[start:end],
                    v[start:end],
                    attn_mask=valid[start:end, None, None, :],
                    dropout_p=0.0,
                )
            )
        output = (
            torch.cat(parts, 0)
            .reshape(batch, nh, nw, self.heads, w, w, dim)
            .permute(0, 3, 6, 1, 4, 2, 5)
            .reshape(batch, channels, hp, wp)
        )
        return output[..., :height, :width]

    def forward(self, x):
        normalized = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = x + self.residual_scale * self.project(self.attend(normalized))
        normalized = self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x + self.residual_scale * self.ffn(normalized)
