"""Semantic consistency and annotation-weighted regional detail losses."""

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F


def component_weights(mask, gamma=0.5, area_floor=9, max_weight=4.0):
    """Normalize inverse-area weights on genuine full-image GT components, before cropping."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    areas = np.bincount(labels.ravel())
    lookup = np.zeros(n + 1, dtype=np.float32)
    if n:
        lookup[1:] = np.maximum(areas[1:], area_floor).astype(np.float32) ** (-gamma)
        weights = lookup[labels]
        normalization = float(weights[mask].mean())
        weights = np.minimum(weights / max(normalization, 1e-12), max_weight)
        weights[~mask] = 0
    else:
        weights = np.zeros(mask.shape, dtype=np.float32)
    return weights, labels, areas


class LesionDetailLoss(nn.Module):
    def __init__(self, laplacian_weight=0.25):
        super().__init__()
        self.laplacian_weight = laplacian_weight

    def forward(self, pred, target, weights):
        if pred.shape != target.shape or weights.shape != (pred.shape[0], 1, *pred.shape[-2:]):
            raise ValueError("Aligned RGB prediction/reference and Bx1xHxW region weights required")
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Invalid region weights")
        difference = pred.float() - target.float()
        w = weights.float()
        boundary = F.max_pool2d(w, 3, stride=1, padding=1)
        kernel = (
            difference.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])[None, None].repeat(
                difference.shape[1], 1, 1, 1
            )
            / 4
        )
        lap = F.conv2d(
            F.pad(difference, (1, 1, 1, 1), mode="replicate"), kernel, groups=difference.shape[1]
        )
        dx = difference[:, :, :, 1:] - difference[:, :, :, :-1]
        dy = difference[:, :, 1:, :] - difference[:, :, :-1, :]
        wx = torch.maximum(w[:, :, :, 1:], w[:, :, :, :-1])
        wy = torch.maximum(w[:, :, 1:, :], w[:, :, :-1, :])

        def mean(error, region):
            return (error.abs() * region).sum() / (region.sum() * difference.shape[1]).clamp_min(
                1.0
            )

        return 0.5 * (mean(dx, wx) + mean(dy, wy)) + self.laplacian_weight * mean(lap, boundary)


def normalize(image):
    mean = image.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = image.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (image - mean) / std


def semantic_loss(prediction, target, label, teacher):
    with torch.no_grad():
        clean = teacher(normalize(target))
        correct = clean.argmax(1).eq(label).float()
    logits = teacher(normalize(prediction.clamp(0, 1)))
    kl = (
        F.kl_div(F.log_softmax(logits / 2, 1), F.softmax(clean / 2, 1), reduction="none").sum(1) * 4
    )
    return (kl * correct).sum() / correct.sum().clamp_min(1)
