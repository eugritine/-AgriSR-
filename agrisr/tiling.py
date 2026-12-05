"""Native-resolution restoration with overlap blending."""

import torch
from torch.nn import functional as F


@torch.inference_mode()
def restore_tiled(model, image, tile=128, overlap=32, device="cuda"):
    if image.ndim != 3 or image.shape[0] != 3 or not 0 <= overlap < tile:
        raise ValueError("Expected RGB CxHxW and valid overlap")
    image = image.detach().cpu().float()
    _, height, width = image.shape
    bottom = max(0, tile - height)
    right = max(0, tile - width)
    if bottom or right:
        image = F.pad(
            image[None],
            (0, right, 0, bottom),
            mode="reflect" if bottom < height and right < width else "replicate",
        )[0]
    _, h, w = image.shape
    stride = tile - overlap

    def starts(length):
        values = list(range(0, length - tile + 1, stride))
        if values[-1] != length - tile:
            values.append(length - tile)
        return values

    window = torch.hann_window(tile, periodic=False).clamp_min(0.05)
    weight = (window[:, None] * window[None, :])[None]
    output = torch.zeros_like(image)
    normalizer = torch.zeros((1, h, w))
    tiles = 0
    for top in starts(h):
        for left in starts(w):
            patch = image[:, top : top + tile, left : left + tile][None].to(device)
            pred = model(patch)[0].float().cpu()
            output[:, top : top + tile, left : left + tile] += pred * weight
            normalizer[:, top : top + tile, left : left + tile] += weight
            tiles += 1
    if not (normalizer > 0).all():
        raise RuntimeError("Uncovered native pixels")
    return (output / normalizer)[:, :height, :width].clamp(0, 1), {
        "tile": tile,
        "overlap": overlap,
        "tiles": tiles,
        "native_height": height,
        "native_width": width,
        "blend": "2D Hann window with1D floor.05, raw output blended before clipping",
        "resized": False,
    }
