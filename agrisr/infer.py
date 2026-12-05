"""Restore one photograph or a directory of photographs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from agrisr.model import load_model
from agrisr.tiling import restore_tiled


class ClippedModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image).clamp(0, 1)


@torch.inference_mode()
def restore(model, image, device="cpu", tile=128, overlap=32):
    if tile:
        return restore_tiled(ClippedModel(model), image, tile, overlap, device)[0]
    height, width = image.shape[-2:]
    pad_h, pad_w = -height % 16, -width % 16
    mode = "reflect" if pad_h < height and pad_w < width else "replicate"
    batch = F.pad(image[None].to(device), (0, pad_w, 0, pad_h), mode=mode)
    return model(batch)[0, :, :height, :width].clamp(0, 1).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model.json")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--save-float", action="store_true")
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(args.config, args.backbone, args.weights, args.device)
    suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    paths = (
        [args.input]
        if args.input.is_file()
        else sorted(p for p in args.input.rglob("*") if p.suffix.lower() in suffixes)
    )
    if not paths:
        parser.error("No input images found")
    for path in paths:
        with Image.open(path) as source:
            array = np.asarray(ImageOps.exif_transpose(source).convert("RGB")).copy()
        image = torch.from_numpy(array).permute(2, 0, 1).float() / 255
        output = restore(model, image, args.device, args.tile, args.overlap)
        if not torch.isfinite(output).all():
            raise ValueError(f"Non-finite restoration: {path.name}")
        relative = Path(path.name) if args.input.is_file() else path.relative_to(args.input)
        # Keep the original extension in the name to distinguish image.jpg/image.png.
        destination = args.output / relative.parent / (relative.name + ".png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        rgb = np.rint(output.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        Image.fromarray(rgb).save(destination)
        if args.save_float:
            np.save(destination.with_suffix(".npy"), output.numpy())
        print(destination)


if __name__ == "__main__":
    main()
