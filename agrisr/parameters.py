"""Spatial-prior adaptation and activation checkpointing."""

import torch
from torch.utils.checkpoint import checkpoint


def select_spatial_priors(model):
    model.eval().requires_grad_(False)
    selected = {}
    for name, param in model.named_parameters():
        if ".denoiser.spatial_priors." in name:
            param.requires_grad_(True)
            selected[name] = param
    assert sum(p.numel() for p in selected.values()) == 6288048
    assert (
        len(
            {
                name.split(".spatial_priors.")[0]
                + ".spatial_priors."
                + name.split(".spatial_priors.")[1].split(".")[0]
                for name in selected
            }
        )
        == 24
    )
    assert all(not p.requires_grad for name, p in model.named_parameters() if name not in selected)
    return selected


def enable_training_checkpointing(model):
    for name in model.net.stage_names:
        block = getattr(model.net, name)
        assert not hasattr(block, "_prior_only_checkpoint_original")
        original = block.forward
        block._prior_only_checkpoint_original = original

        def forward(*args, _original=original, **kwargs):
            if not torch.is_grad_enabled():
                return _original(*args, **kwargs)
            return checkpoint(_original, *args, use_reentrant=False, **kwargs)

        block.forward = forward
