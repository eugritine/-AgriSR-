"""Full-rank observation-conditioned U_y D_y(p) V_y^T latent operators.

Two headwise Cayley rotations are orthogonal; native CLIP fields predict
positive bounded singular gains. This preserves the data objective and PGD
format while avoiding information loss through a rank-deficient forward map.
The resulting transform acts in the learned feature space.
"""

import copy
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


def cayley_rotation(raw):
    skew = 0.5 * (raw - raw.transpose(-2, -1))
    eye = torch.eye(raw.shape[-1], device=raw.device, dtype=raw.dtype)
    return torch.linalg.solve(eye - skew, eye + skew)


def rotation_singular_bounds(rotation):
    # Bounds apply to the computed rotation too, allowing numerical deviation
    # from orthogonality: eigenvalues(R^T R) lie within 1 +/- ||R^T R-I||inf.
    eye = torch.eye(rotation.shape[-1], device=rotation.device, dtype=rotation.dtype)
    error = (rotation.transpose(-2, -1) @ rotation - eye).abs().sum(-1).amax(-1)
    return (1 - error).clamp_min(0).sqrt(), (1 + error).sqrt()


@dataclass
class SpectralOperatorState:
    left: torch.Tensor
    right: torch.Tensor
    gain: torch.Tensor
    norm_upper: torch.Tensor
    singular_lower: torch.Tensor


def apply_spectral_operator(x, state, adjoint=False):
    batch, channels, height, width = x.shape
    heads = state.left.shape[1]

    def rotate(value, matrix):
        return (matrix @ value.reshape(batch, heads, channels // heads, height * width)).reshape_as(
            value
        )

    if adjoint:
        return rotate(rotate(x, state.left.transpose(-2, -1)) * state.gain, state.right)
    return rotate(rotate(x, state.right.transpose(-2, -1)) * state.gain, state.left)


class SpectralLatentGDM(nn.Module):
    def __init__(self, original, gain_limit=4.0, conditional_steps=False):
        super().__init__()
        if gain_limit <= 1:
            raise ValueError("Gain bound must exceed one.")
        self.channels = original.phi.project_out.weight.shape[0]
        # Full-channel rotations can align the two learned latent bases;
        # fixing separate attention heads would forbid cross-head alignment.
        self.heads = 1
        per_head = self.channels
        self.log_gain_limit = math.log(gain_limit)
        self.query = nn.Conv2d(self.channels, self.channels, 1, bias=False)
        self.query_depthwise = nn.Conv2d(
            self.channels, self.channels, 3, padding=1, groups=self.channels, bias=False
        )
        self.key = copy.deepcopy(original.phi.k)
        self.key_depthwise = copy.deepcopy(original.phi.k_dwconv)
        self.temperature = nn.Parameter(
            original.phi.temperature.detach().mean(0, keepdim=True).clone()
        )
        self.linear = copy.deepcopy(original.linear)
        self.prompt_param = nn.Parameter(original.prompt_param.detach().clone())
        with torch.no_grad():
            self.query.weight.copy_(original.phi.qv.weight[: self.channels])
            self.query_depthwise.weight.copy_(original.phi.qv_dwconv.weight[: self.channels])
        self.rotation_raw = nn.Parameter(torch.zeros(2, self.heads, per_head, per_head))
        self.rotation_strength = nn.Parameter(torch.zeros(2, self.heads))
        self.gain_head = nn.Conv2d(32, self.channels, 1)
        nn.init.zeros_(self.gain_head.weight)
        nn.init.zeros_(self.gain_head.bias)
        self.r = nn.Parameter(torch.zeros_like(original.r))
        if conditional_steps:
            self.step_head = nn.Sequential(
                nn.LayerNorm(512), nn.Linear(512, 64), nn.GELU(), nn.Linear(64, 1)
            )
            nn.init.zeros_(self.step_head[-1].weight)
            nn.init.zeros_(self.step_head[-1].bias)

    def step_size(self, state, features):
        logit = self.r
        if hasattr(self, "step_head"):
            logit = logit + 4 * self.step_head(features).squeeze(-1).tanh()
        return 1.8 * logit.sigmoid() / state.norm_upper.square()

    def make_state(self, observation, features, transport, field=None):
        if field is None:
            raise ValueError("Spectral operator requires native CLIP local fields.")
        batch, channels, height, width = observation.shape
        weights = self.linear(features).softmax(-1)[:, :, None, None, None]
        prompt = F.interpolate(
            (weights * self.prompt_param).sum(1), (height, width), mode="bilinear"
        )
        q = self.query_depthwise(self.query(observation))
        k = self.key_depthwise(self.key(prompt))
        q = F.normalize(q.reshape(batch, self.heads, channels // self.heads, -1), dim=-1)
        k = F.normalize(k.reshape(batch, self.heads, channels // self.heads, -1), dim=-1)
        attention = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(-1)
        skew = attention - attention.transpose(-2, -1)
        raw = (
            self.rotation_raw.tanh()[:, None]
            + self.rotation_strength.tanh()[:, None, :, None, None] * skew[None]
        )
        rotations = cayley_rotation(raw)
        left, right = rotations.unbind(0)
        code = F.interpolate(field, (height, width), mode="bilinear", align_corners=False)
        gain = (self.log_gain_limit * self.gain_head(code).tanh()).exp()
        low_left, high_left = rotation_singular_bounds(left)
        low_right, high_right = rotation_singular_bounds(right)
        upper = gain.flatten(1).amax(1) * high_left.amax(1) * high_right.amax(1) + 1e-6
        lower = gain.flatten(1).amin(1) * low_left.amin(1) * low_right.amin(1)
        return SpectralOperatorState(left, right, gain, upper, lower)

    def forward(self, x, observation, condition):
        features, transport, field, *_ = condition
        state = self.make_state(observation, features, transport, field)
        residual = apply_spectral_operator(x, state) - observation
        gradient = apply_spectral_operator(residual, state, True)
        eta = self.step_size(state, features)
        return x - eta[:, None, None, None] * gradient
