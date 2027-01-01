"""Construct a single restoration network. The detector-facing API is agrisr.AgriSR."""

import copy
import json
from pathlib import Path

import torch
from torch import nn

from agrisr.net.latent_operator import LatentConditionCLIP, LatentOperatorVLUNet
from agrisr.weights import apply_partial


class RestorationNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        options = copy.deepcopy(config["latent_operator"])
        routed = options.pop("routed_pmms", False)
        family = options.pop("operator_family", "attention")
        gain_limit = options.pop("gain_limit", 4.0)
        conditional = options.pop("conditional_steps", False)
        spatial = options.pop("spatial_prior", False)
        bound = options.pop("bound_mode", "factor")
        self.net = LatentOperatorVLUNet(
            bound_mode=bound,
            spatial_diagonal=options.get("spatial_diagonal", False),
            routed_pmms=routed,
            operator_family=family,
            gain_limit=gain_limit,
            conditional_steps=conditional,
            spatial_prior=spatial,
            **config["network"]
        )
        self.original_condition = LatentConditionCLIP(
            config["priors"]["clip_pretrained"],
            config["priors"]["baseline_clip_checkpoint"],
            **options
        )
        self.prior_encoders = self.structure = None

    def forward(self, image):
        return self.net(image, self.original_condition(image))


# Keep the original module-level import usable by existing training scripts.
AgriSR = RestorationNetwork


def load_model(config, backbone, adaptation=None, device="cpu"):
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text())
    model = RestorationNetwork(config)
    state = torch.load(backbone, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval().requires_grad_(False)
    if adaptation:
        fitted = torch.load(adaptation, map_location="cpu", weights_only=True)
        apply_partial(model, fitted["priors"])
    return model.to(device)
