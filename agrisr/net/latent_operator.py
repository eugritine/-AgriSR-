"""Original multiscale PMMs with observation-fixed linear attention operators.

Each stage uses z=x-eta*A_y^T(A_y*x-E_i(y)), then its original transformer PMM.
Query/channel attention is fixed by the observation branch, not the PGD variable.
Internal CLIP Q/K attention also transports the latent variable spatially. The
backprojection is the actual adjoint; no independent nonlinear phit network.
The data-step size is normalized by the conditional operator bound.
"""

from dataclasses import dataclass
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from agrisr.net.backbone import VLUNet
from agrisr.net.operator_unfold import (
    OperatorCLIPBlock,
    native_condition_views,
    pool_rgb,
    unpool_rgb,
    merge_condition_fields,
)
from agrisr.net.conditioning import BaselineCondition, preprocess_clip
from agrisr.net.spectral_operator import (
    SpectralOperatorState,
    apply_spectral_operator,
    SpectralLatentGDM,
)


def matrix_norm_bound(weight):
    """||W||2 <= min(||W||F, ||(W^T W)^2||inf^(1/4)); no SVD needed."""
    matrix = weight.flatten(1)
    if matrix.dtype != torch.float64:
        matrix = matrix.float()
    gram = matrix.T @ matrix
    squared = gram @ gram
    bound = squared.abs().sum(-1).amax().clamp_min(1e-24).pow(0.25)
    return torch.minimum(matrix.norm(), bound)


def fused_kernel_bound(attention, pointwise, depthwise, output):
    """A_ch=sum_t K_t Shift_t, so ||A_ch||2 <= sum_t||K_t||F.

    K_t=Wo P_y diag(d_t) Wv. Fusing retains cancellation that a product of
    separate factor norms loses, while zero-padded spatial shifts have norm<=1.
    """
    batch, heads, per_head, _ = attention.shape
    channels = heads * per_head
    left = torch.einsum(
        "ohd,bhde->bohe", output.flatten(1).reshape(channels, heads, per_head), attention
    ).reshape(batch, channels, channels)
    kernels = (left[:, None] * depthwise.flatten(1).T[None, :, None, :]) @ pointwise.flatten(1)
    return torch.linalg.vector_norm(kernels, dim=(-2, -1)).sum(-1)


@dataclass
class LatentOperatorState:
    channel_attention: torch.Tensor
    spatial_transport: torch.Tensor
    value_pointwise: torch.Tensor
    value_depthwise: torch.Tensor
    output_pointwise: torch.Tensor
    spatial_strength: torch.Tensor
    norm_upper: torch.Tensor
    diagonal: torch.Tensor | None = None


def apply_latent_operator(x, state, adjoint=False):
    if isinstance(state, SpectralOperatorState):
        return apply_spectral_operator(x, state, adjoint)
    batch, channels, height, width = x.shape
    heads = state.channel_attention.shape[1]
    if channels % heads:
        raise ValueError("Latent channels must divide attention heads.")
    if adjoint:
        value = F.conv_transpose2d(x, state.output_pointwise)
        value = value.reshape(batch, heads, channels // heads, height * width)
        value = state.channel_attention.transpose(-2, -1) @ value
        value = value.reshape_as(x)
        value = F.conv_transpose2d(value, state.value_depthwise, padding=1, groups=channels)
        value = F.conv_transpose2d(value, state.value_pointwise)
    else:
        value = F.conv2d(x, state.value_pointwise)
        value = F.conv2d(value, state.value_depthwise, padding=1, groups=channels)
        value = value.reshape(batch, heads, channels // heads, height * width)
        value = (state.channel_attention @ value).reshape_as(x)
        value = F.conv2d(value, state.output_pointwise)
    grid = math.isqrt(state.spatial_transport.shape[-1])
    low = pool_rgb(x, grid).flatten(2)
    matrix = state.spatial_transport if adjoint else state.spatial_transport.transpose(-2, -1)
    spatial = unpool_rgb((low @ matrix).reshape(batch, channels, grid, grid), (height, width))
    result = value + state.spatial_strength * spatial
    return result if state.diagonal is None else result + state.diagonal * x


class ConsistentLatentGDM(nn.Module):
    def __init__(self, original, bound_mode="factor", spatial_diagonal=False):
        super().__init__()
        if bound_mode not in ("factor", "fused"):
            raise ValueError(bound_mode)
        self.bound_mode = bound_mode
        self.channels = original.phi.project_out.weight.shape[0]
        self.phi = original.phi
        self.linear = original.linear
        self.prompt_param = original.prompt_param
        self.de_dim = original.de_dim
        # r is now an unconstrained step logit, not the original scalar multiplier.
        self.r = nn.Parameter(torch.zeros_like(original.r))
        self.spatial_strength = nn.Parameter(torch.zeros(()))
        self._norm_cache = None
        self._norm_cache_key = None
        if spatial_diagonal:
            channels = original.phi.project_out.weight.shape[0]
            self.diagonal_head = nn.Conv2d(32, channels, 1)
            nn.init.zeros_(self.diagonal_head.weight)
            nn.init.zeros_(self.diagonal_head.bias)

    def train(self, mode=True):
        self._norm_cache = None
        self._norm_cache_key = None
        return super().train(mode)

    def _apply(self, fn):
        self._norm_cache = None
        self._norm_cache_key = None
        return super()._apply(fn)

    def prompt(self, features, size):
        weights = self.linear(features).softmax(-1)[:, :, None, None, None]
        prompt = (weights * self.prompt_param).sum(1)
        return F.interpolate(prompt, size, mode="bilinear")

    def make_state(self, observation, features, transport, field=None):
        batch, channels, height, width = observation.shape
        prompt = self.prompt(features, (height, width))
        # Freeze the query *as a function of observed y*, so A_y(z) is linear in z.
        query = F.conv2d(observation, self.phi.qv.weight[:channels])
        query = F.conv2d(query, self.phi.qv_dwconv.weight[:channels], padding=1, groups=channels)
        key = self.phi.k_dwconv(self.phi.k(prompt))
        heads = self.phi.num_heads
        query = F.normalize(query.reshape(batch, heads, channels // heads, -1), dim=-1)
        key = F.normalize(key.reshape(batch, heads, channels // heads, -1), dim=-1)
        attention = ((query @ key.transpose(-2, -1)) * self.phi.temperature).softmax(-1)
        pointwise = self.phi.qv.weight[channels:]
        depthwise = self.phi.qv_dwconv.weight[channels:]
        output = self.phi.project_out.weight
        cacheable = not self.training or not (
            pointwise.requires_grad or depthwise.requires_grad or output.requires_grad
        )
        cache_key = tuple(
            (weight.data_ptr(), weight._version) for weight in (pointwise, depthwise, output)
        )
        if not cacheable or self._norm_cache is None or cache_key != self._norm_cache_key:
            static = (
                matrix_norm_bound(pointwise)
                * matrix_norm_bound(output)
                * depthwise.abs().sum((1, 2, 3)).amax()
            )
            if cacheable:
                self._norm_cache = static.detach()
                self._norm_cache_key = cache_key
        else:
            static = self._norm_cache
        # Each head is a separate channel block; use the largest induced-norm bound.
        channel_bound = (
            (attention.abs().sum(-1).amax(-1) * attention.abs().sum(-2).amax(-1)).sqrt().amax(-1)
        )
        beta = 0.25 * self.spatial_strength.tanh()
        transport_bound = transport.norm(dim=(-2, -1))
        channel_bound = static * channel_bound
        if self.bound_mode == "fused":
            channel_bound = torch.minimum(
                channel_bound, fused_kernel_bound(attention, pointwise, depthwise, output)
            )
        bound = channel_bound + beta.abs() * transport_bound
        diagonal = None
        if hasattr(self, "diagonal_head"):
            if field is None:
                raise ValueError("Spatial diagonal operator requires a CLIP local field.")
            code = F.interpolate(field, (height, width), mode="bilinear", align_corners=False)
            diagonal = 0.25 * self.diagonal_head(code).tanh()
            bound = bound + diagonal.abs().flatten(1).amax(1)
        bound = bound.clamp_min(1) + 1e-6
        return LatentOperatorState(
            attention, transport, pointwise, depthwise, output, beta, bound, diagonal
        )

    def forward(self, x, observation, condition):
        features, transport, *fields = condition
        state = self.make_state(observation, features, transport, fields[0] if fields else None)
        residual = apply_latent_operator(x, state) - observation
        gradient = apply_latent_operator(residual, state, adjoint=True)
        eta = 1.8 * self.r.sigmoid() / state.norm_upper.square()
        return x - eta[:, None, None, None] * gradient


class RoutedLatentPMM(nn.Module):
    """Universal prior network f(z): its gate reads z only, never y/CLIP.

    Training labels supervise experts/gates; inference dispatch is internal.
    Each expert applies a learned proximal-style mapping.
    """

    def __init__(self, original, channels, spatial_prior=False):
        super().__init__()
        self.blocks = original.blocks
        self.expert_blocks = nn.ModuleList([copy.deepcopy(original.blocks) for _ in range(2)])
        self.routing_head = nn.Sequential(
            nn.LayerNorm(2 * channels), nn.Linear(2 * channels, 64), nn.GELU(), nn.Linear(64, 3)
        )
        nn.init.zeros_(self.routing_head[-1].weight)
        nn.init.zeros_(self.routing_head[-1].bias)
        self.last_logits = None
        if spatial_prior:
            from agrisr.net.spatial_prior import OverlapSpatialPrior

            options = {} if spatial_prior is True else dict(spatial_prior)
            self.spatial_priors = nn.ModuleList(
                [OverlapSpatialPrior(channels, **options) for _ in range(3)]
            )

    def forward(self, x, groups=None):
        code = torch.cat([x.mean((2, 3)), x.var((2, 3), unbiased=False).clamp_min(1e-8).sqrt()], 1)
        self.last_logits = self.routing_head(code)
        if groups is not None:
            if not self.training:
                raise ValueError("Evaluation PMM never accepts task labels.")
            if (
                groups.shape != (x.shape[0],)
                or groups.dtype != torch.long
                or not ((groups >= 0) & (groups < 3)).all()
            ):
                raise ValueError("Expected one training group0/1/2 per image.")
        routes = self.last_logits.argmax(-1) if groups is None else groups
        result = torch.zeros_like(x)
        for group, expert in enumerate((self.blocks, *self.expert_blocks)):
            indices = (routes == group).nonzero(as_tuple=True)[0]
            if indices.numel():
                output = expert(x.index_select(0, indices))
                if hasattr(self, "spatial_priors"):
                    output = self.spatial_priors[group](output)
                result = result.index_copy(0, indices, output)
        return result


class RoutedLatentBlock(nn.Module):
    def __init__(self, original, spatial_prior=False):
        super().__init__()
        self.gradient_descent = original.gradient_descent
        channels = self.gradient_descent.channels
        self.denoiser = RoutedLatentPMM(original.denoiser, channels, spatial_prior)

    def forward(self, x, observation, condition):
        x = self.gradient_descent(x, observation, condition)
        groups = condition[3] if len(condition) > 3 else None
        return self.denoiser(x, groups), observation


class LatentOperatorVLUNet(VLUNet):
    stage_names = (
        "encoder_level1",
        "encoder_level2",
        "encoder_level3",
        "latent",
        "decoder_level3",
        "decoder_level2",
        "decoder_level1",
        "refinement",
    )

    def __init__(
        self,
        bound_mode="factor",
        spatial_diagonal=False,
        routed_pmms=False,
        operator_family="attention",
        gain_limit=4.0,
        conditional_steps=False,
        spatial_prior=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if operator_family not in ("attention", "spectral_cayley"):
            raise ValueError(operator_family)
        if conditional_steps and operator_family != "spectral_cayley":
            raise ValueError("Conditional spectral steps require spectral family.")
        if operator_family == "spectral_cayley" and not spatial_diagonal:
            raise ValueError("Spectral family needs native local CLIP fields.")
        if routed_pmms and not spatial_diagonal:
            raise ValueError("Routed latent PMMs currently require the spatial-condition tuple.")
        if spatial_prior and not routed_pmms:
            raise ValueError("Spatial prior adapters currently require routed PMMs.")
        self.routed_pmms = routed_pmms
        for name in self.stage_names:
            block = getattr(self, name)
            block.gradient_descent = (
                SpectralLatentGDM(block.gradient_descent, gain_limit, conditional_steps)
                if operator_family == "spectral_cayley"
                else ConsistentLatentGDM(
                    block.gradient_descent, bound_mode=bound_mode, spatial_diagonal=spatial_diagonal
                )
            )
            if routed_pmms:
                setattr(self, name, RoutedLatentBlock(block, spatial_prior))

    def routing_logits(self):
        if not self.routed_pmms:
            raise ValueError("Routing disabled.")
        return torch.stack([getattr(self, n).denoiser.last_logits for n in self.stage_names], 1)

    def import_baseline(self, source):
        target = self.state_dict()
        copied = []
        new = []
        for name, value in target.items():
            if (
                name.endswith(".gradient_descent.r")
                or name.endswith(".gradient_descent.spatial_strength")
                or ".gradient_descent.diagonal_head." in name
            ):
                new.append(name)
            else:
                if name not in source or value.shape != source[name].shape:
                    raise ValueError(f"Warm-start mismatch:{name}")
                target[name] = source[name]
                copied.append(name)
        ignored = sorted(set(source) - set(target))
        if not all(".gradient_descent.phit." in n for n in ignored):
            raise ValueError(f"Unexpected discarded baseline keys:{ignored}")
        self.load_state_dict(target, strict=True)
        return {
            "copied_tensor_names": copied,
            "reinitialized_step_and_spatial_parameters": new,
            "removed_independent_phit_tensor_names": ignored,
        }

    def observation_pyramid(self, image):
        """Exactly the original observation branch, including shared down1_2."""
        one = self.patch_embed_i(image)
        two = self.down1_2(one)
        three = self.down2_3_i(two)
        latent = self.down3_4_i(three)
        dec3 = self.reduce_chan_level3_img(torch.cat([self.up4_3_i(latent), three], 1))
        dec2 = self.reduce_chan_level2_img(torch.cat([self.up3_2_i(dec3), two], 1))
        dec1 = torch.cat([self.up2_1_i(dec2), one], 1)
        return dict(zip(self.stage_names, (one, two, three, latent, dec3, dec2, dec1, dec1)))

    def paired_operator_calibration(self, observation, clean, condition):
        """Training-only feature calibration; no GT is used by forward().

        Penalize ||A_y E_i(gt)-E_i(y)||^2 / mean(E_i(y)^2). E_i is the
        original observation branch, used here as a clean-feature proxy, not
        asserted equal to the unknown true intermediate PGD solution. Stop
        gradients through both feature targets to avoid collapse by rescaling
        that branch. Only the conditional operator/CLIP receives this loss.
        Calibration aligns the conditional feature transform.
        """
        with torch.no_grad():
            observed = self.observation_pyramid(observation)
            targets = self.observation_pyramid(clean)
        features, transport, *fields = condition
        losses = []
        for name in self.stage_names:
            block = getattr(self, name).gradient_descent
            state = block.make_state(
                observed[name], features, transport, fields[0] if fields else None
            )
            residual = apply_latent_operator(targets[name], state) - observed[name]
            numerator = residual.square().mean((1, 2, 3))
            denominator = observed[name].square().mean((1, 2, 3)).clamp_min(1e-6)
            losses.append((numerator / denominator).mean())
        return torch.stack(losses).mean()


def native_degradation_descriptors(image, grid=7):
    """27 amplitude-preserving local statistics, computed before CLIP resizing.

    Color means/std, three high-pass scales and four directional differences
    retain weak degradation cues that semantic CLIP features may discard.
    The descriptors summarize the observed image.
    """
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("Expected BCHW RGB.")
    pool = lambda x: F.adaptive_avg_pool2d(x, (grid, grid))
    mean = pool(image)
    std = (pool(image.square()) - mean.square()).clamp_min(0).add(1e-8).sqrt()
    energy = []
    for size in (3, 7, 15):
        smooth = F.avg_pool2d(F.pad(image, (size // 2,) * 4, mode="replicate"), size, stride=1)
        energy.append(pool((image - smooth).square()).add(1e-8).sqrt())
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        padded = F.pad(image, (1, 1, 1, 1), mode="replicate")
        shifted = padded[..., 1 + dy : 1 + dy + image.shape[-2], 1 + dx : 1 + dx + image.shape[-1]]
        energy.append(pool((image - shifted).square()).add(1e-8).sqrt())
    # Preserve absolute noise magnitude in the descriptors.
    return (
        torch.cat([mean, torch.log1p(10 * std), *[torch.log1p(10 * x) for x in energy]], 1)
        .flatten(2)
        .transpose(1, 2)
    )


class DegradationTokenAttention(nn.Module):
    """Native statistics form K/V memory for internal CLIP Q/K/V adaptation."""

    def __init__(self, width, hidden=64):
        super().__init__()
        self.query = nn.Linear(width, hidden, bias=False)
        self.statistics = nn.Sequential(nn.Linear(27, hidden), nn.GELU())
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.output = nn.Linear(hidden, 3 * width, bias=False)
        nn.init.zeros_(self.output.weight)
        self.descriptors = None

    def forward(self, tokens):
        if self.descriptors is None:
            raise RuntimeError("Native degradation tokens were not supplied.")
        memory = self.statistics(self.descriptors)
        weights = (
            self.query(tokens) @ self.key(memory).transpose(-2, -1) / math.sqrt(memory.shape[-1])
        ).softmax(-1)
        # Aligned local memory plus global content-addressed memory.
        local = torch.cat([memory.mean(1, keepdim=True), memory], 1)
        if tokens.shape[1] != local.shape[1]:
            raise ValueError("CLIP patch grid must match degradation grid.")
        return self.output(weights @ self.value(memory) + self.value(local))


class CLIPInternalBlock(nn.Module):
    """Preserve standard LND block API while exposing adapted spatial attention."""

    def __init__(self, base, width, rank, degradation_tokens=False):
        super().__init__()
        self.operator = OperatorCLIPBlock(base, width, rank)
        self.transport = None
        if degradation_tokens:
            self.degradation_attention = DegradationTokenAttention(width)

    def forward(self, x, attn_mask=None):
        if attn_mask is not None:
            raise ValueError("Image-only CLIP block expects no attention mask.")
        output, self.transport = self.operator(
            x.transpose(0, 1), getattr(self, "degradation_attention", None)
        )
        self.patch_tokens = output[:, 1:]
        return output.transpose(0, 1)


def spatial_condition_views(image, patch=128, stride=96):
    """Native five first, followed by enough native tiles to cover the image.

    The first views retain the old global conditioning exactly. Remaining
    tiles supply local fields with no uncovered holes or view-coordinate mix.
    """
    h, w = image.shape[-2:]
    image = F.pad(image, (0, max(0, patch - w), 0, max(0, patch - h)), mode="replicate")
    h, w = image.shape[-2:]
    native = list(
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

    def starts(n):
        points = list(range(0, n - patch + 1, stride))
        return points if points[-1] == n - patch else points + [n - patch]

    positions = list(dict.fromkeys(native + [(i, j) for i in starts(h) for j in starts(w)]))
    views = torch.stack(
        [image[..., i : i + patch, j : j + patch] for i, j in positions], 1
    ).flatten(0, 1)
    return views, positions, (h, w), len(native)


class LatentConditionCLIP(nn.Module):
    def __init__(
        self,
        pretrained,
        checkpoint,
        rank=8,
        layers=(2, 5, 8, 11),
        view_mode="native_five",
        degradation_tokens=False,
        spatial_diagonal=False,
    ):
        super().__init__()
        if view_mode not in ("full", "native_five"):
            raise ValueError(view_mode)
        if degradation_tokens and view_mode != "native_five":
            raise ValueError("Native degradation memory requires native views.")
        if spatial_diagonal and view_mode != "native_five":
            raise ValueError("Local operator fields require native views.")
        self.encoder = BaselineCondition(pretrained, checkpoint).encoder
        self.layers = tuple(layers)
        self.view_mode = view_mode
        self.degradation_tokens = degradation_tokens
        self.spatial_diagonal = spatial_diagonal
        visual = self.encoder.ad_imageEncoder.clip_model.visual
        width = visual.class_embedding.numel()
        for index in layers:
            visual.transformer.resblocks[index] = CLIPInternalBlock(
                visual.transformer.resblocks[index], width, rank, degradation_tokens
            )
        self.layer_weights = nn.Parameter(torch.zeros(len(layers)))
        if spatial_diagonal:
            self.local_code = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.Tanh())

    def import_baseline(self, source):
        target = self.encoder.state_dict()
        copied = []
        added = []
        for name, value in target.items():
            original = name.replace(".operator.base.", ".")
            if original in source:
                if value.shape != source[original].shape:
                    raise ValueError(f"Condition warm-start mismatch:{name}")
                target[name] = source[original]
                copied.append(name)
            elif (
                ".operator.query_delta." in name
                or ".operator.key_delta." in name
                or ".degradation_attention." in name
            ):
                added.append(name)
            else:
                raise ValueError(f"Unexpected condition key:{name}")
        self.encoder.load_state_dict(target, strict=True)
        return {"copied_tensor_count": len(copied), "new_internal_low_rank_tensor_names": added}

    def forward(self, image):
        batch = image.shape[0]
        if self.spatial_diagonal:
            views, positions, padded_size, native_count = spatial_condition_views(image)
            count = len(positions)
        elif self.view_mode == "native_five":
            views, count = native_condition_views(image)
        else:
            views, count = image, 1
        visual = self.encoder.ad_imageEncoder.clip_model.visual
        if self.degradation_tokens:
            descriptors = native_degradation_descriptors(views)
            for i in self.layers:
                visual.transformer.resblocks[i].degradation_attention.descriptors = descriptors
        try:
            features = self.encoder.get_image_features(preprocess_clip(views)).float()
        finally:
            if self.degradation_tokens:
                for i in self.layers:
                    visual.transformer.resblocks[i].degradation_attention.descriptors = None
        matrices = [visual.transformer.resblocks[i].transport for i in self.layers]
        transport = sum(w * matrix for w, matrix in zip(self.layer_weights.softmax(0), matrices))
        transport = transport / transport.norm(dim=(-2, -1), keepdim=True).clamp_min(1)
        features = features.reshape(batch, count, -1)
        transport = transport.reshape(batch, count, 49, 49)
        if self.spatial_diagonal:
            tokens = visual.transformer.resblocks[self.layers[-1]].patch_tokens
            code = self.local_code(tokens).transpose(1, 2).reshape(batch * count, 32, 7, 7)
            tiles = F.interpolate(code, (128, 128), mode="bilinear", align_corners=False).reshape(
                batch, count, 32, 128, 128
            )
            field = merge_condition_fields(tiles, positions, padded_size)[
                ..., : image.shape[-2], : image.shape[-1]
            ]
            return features[:, :native_count].mean(1), transport[:, :native_count].mean(1), field
        return features.mean(1), transport.mean(1)
