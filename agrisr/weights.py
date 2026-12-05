"""Checkpoint-compatible spatial-prior weight loading."""

from hashlib import sha256
import torch


def prior_parameters(model):
    selected = {n: p for n, p in model.named_parameters() if ".denoiser.spatial_priors." in n}
    assert sum(p.numel() for p in selected.values()) == 6288048
    assert len(selected) == 288
    return selected


def execution_signature(model):
    return {
        "training": [(n, m.training) for n, m in model.named_modules()],
        "requires_grad": [(n, p.requires_grad) for n, p in model.named_parameters()],
        "checkpoint_wrapped": [
            n for n, m in model.named_modules() if hasattr(m, "_prior_only_checkpoint_original")
        ],
    }


def validate_partial(model, weights):
    selected = prior_parameters(model)
    assert set(weights) == set(selected), "Partial prior keys differ"
    for n, p in selected.items():
        t = weights[n]
        assert isinstance(t, torch.Tensor) and t.device.type == "cpu"
        assert t.shape == p.shape and t.dtype == p.dtype, n
        assert bool(torch.isfinite(t).all()), n
    return selected


def apply_partial(model, weights):
    selected = validate_partial(model, weights)
    signature = execution_signature(model)
    assert not signature[
        "checkpoint_wrapped"
    ], "Training checkpoint wrapper forbidden for inference"
    assert all(
        not flag for _, flag in signature["training"]
    ), "Inference model must already be eval"
    with torch.no_grad():
        for n, p in selected.items():
            p.copy_(weights[n])
    assert execution_signature(model) == signature
    return signature


def parameter_digest(model, exclude_priors=False):
    h = sha256()
    for n, p in model.named_parameters():
        if exclude_priors and ".denoiser.spatial_priors." in n:
            continue
        h.update(n.encode())
        h.update(str(p.dtype).encode())
        h.update(str(tuple(p.shape)).encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
