"""CLIP conditioning for the restoration backbone."""

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def clip_model(pretrained):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained=pretrained)
    return model


def preprocess_clip(image):
    """Differentiable tensor equivalent of baseline resize-short-side/center crop."""
    h, w = image.shape[-2:]
    size = (224, int(224 * w / h)) if h <= w else (int(224 * h / w), 224)
    image = F.interpolate(image, size=size, mode="bicubic", align_corners=False, antialias=True)
    top, left = int(round((size[0] - 224) / 2)), int(round((size[1] - 224) / 2))
    image = image[:, :, top : top + 224, left : left + 224]
    mean = image.new_tensor((0.48145466, 0.4578275, 0.40821073))[None, :, None, None]
    std = image.new_tensor((0.26862954, 0.26130258, 0.27577711))[None, :, None, None]
    return (image - mean) / std


class BaselineCondition(nn.Module):
    def __init__(self, pretrained, checkpoint, view_mode="full"):
        super().__init__()
        if view_mode not in ("full", "native_five"):
            raise ValueError(view_mode)
        self.view_mode = view_mode
        from agrisr.net.clip_adapter import DA_adapter

        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError(f"VLU-Net tuned CLIP checkpoint is required: {checkpoint}")
        self.encoder = DA_adapter(clip_model(pretrained))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if "learnable_params" not in payload:
            raise ValueError("Expected original clip_tuned.pth with learnable_params.")
        state = payload["learnable_params"]
        result = self.encoder.load_state_dict(state, strict=False)
        missing_adapter = [x for x in result.missing_keys if ".adapter." in x]
        if missing_adapter or result.unexpected_keys:
            raise ValueError(f"Incompatible tuned CLIP weights: {result}")
        self.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, lq):
        if self.view_mode == "native_five":
            from agrisr.net.operator_unfold import native_condition_views

            views, count = native_condition_views(lq)
            features = self.encoder.get_image_features(preprocess_clip(views)).float()
            return features.reshape(lq.shape[0], count, -1).mean(1)
        return self.encoder.get_image_features(preprocess_clip(lq)).float()
