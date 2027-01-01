"""Native-resolution restoration with overlap blending."""

import torch
from torch.nn import functional as F


@torch.inference_mode()
def restore_tiled(model, image, tile=128, overlap=32, device="cuda", batch_size=1):
    if image.ndim != 3 or image.shape[0] != 3 or not 0 <= overlap < tile:
        raise ValueError("Expected RGB CxHxW and valid overlap")
    if batch_size < 1:
        raise ValueError("Expected a positive tile batch size")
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
    windows = [(y, x) for y in starts(h) for x in starts(w)]
    for i in range(0, len(windows), batch_size):
        group = windows[i : i + batch_size]
        batch = torch.stack([image[:, y : y + tile, x : x + tile] for y, x in group])
        predictions = model(batch.to(device)).float().cpu()
        if predictions.shape != batch.shape or not torch.isfinite(predictions).all():
            raise ValueError("Expected a finite RGB reconstruction for each tile")
        for pred, (y, x) in zip(predictions, group):
            output[:, y : y + tile, x : x + tile] += pred * weight
            normalizer[:, y : y + tile, x : x + tile] += weight
    if not (normalizer > 0).all():
        raise RuntimeError("Uncovered native pixels")
    return (output / normalizer)[:, :height, :width].clamp(0, 1), {
        "tile": tile,
        "overlap": overlap,
        "tiles": len(windows),
        "native_height": height,
        "native_width": width,
        "blend": "2D Hann window with a 0.05 floor per axis",
        "resized": False,
    }
