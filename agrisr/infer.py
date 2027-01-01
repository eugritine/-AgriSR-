"""Restore one photograph or a directory of photographs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from agrisr.gate import AgriSR, Gate, _fuse, read_rgb, score
from agrisr.model import load_model
from agrisr.tiling import restore_tiled


class ClippedModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image).clamp(0, 1)


@torch.inference_mode()
def restore(model, image, device="cpu", tile=128, overlap=32, batch_size=1):
    if tile:
        return restore_tiled(
            ClippedModel(model), image, tile, overlap, device, batch_size
        )[0]
    height, width = image.shape[-2:]
    pad_h, pad_w = -height % 16, -width % 16
    mode = "reflect" if pad_h < height and pad_w < width else "replicate"
    batch = F.pad(image[None].to(device), (0, pad_w, 0, pad_h), mode=mode)
    return model(batch)[0, :, :height, :width].clamp(0, 1).cpu()


def make_restorer(
    config,
    backbone,
    weights,
    device="cpu",
    tile=128,
    overlap=32,
    batch_size=1,
    *,
    return_float=False,
):
    """Construct a lazy native-resolution RGB restorer for one fit."""
    if batch_size < 1 or tile < 0 or (tile and (tile % 16 or not 0 <= overlap < tile)):
        raise ValueError(
            "Use a positive batch size, tile multiple of 16 and 0 <= overlap < tile"
        )
    model = None

    def predict(rgb):
        nonlocal model
        if model is None:
            model = load_model(config, backbone, weights, device)
        image = (
            torch.from_numpy(np.ascontiguousarray(rgb))
            .permute(2, 0, 1)
            .contiguous()
            .float()
            / 255
        )
        output = restore(model, image, device, tile, overlap, batch_size)
        if output.shape != image.shape or not torch.isfinite(output).all():
            raise ValueError(
                "Expected a finite RGB reconstruction on the original grid"
            )
        if return_float:
            return output.numpy()
        return np.rint(output.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model.json")
    parser.add_argument("--backbone", required=True)
    parser.add_argument(
        "--weights",
        type=Path,
        nargs="+",
        required=True,
        help="Three fitted checkpoints for AgriSR or one for a single-fit control",
    )
    parser.add_argument(
        "--always-restore",
        action="store_true",
        help="Use one fit without the gate or horizontal reflection",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Tiles evaluated in each batch"
    )
    parser.add_argument(
        "--save-float",
        action="store_true",
        help="Also store the detector input as a CHW array in [0, 1]",
    )
    args = parser.parse_args()
    if len(args.weights) not in (1, 3) or (
        args.always_restore and len(args.weights) != 1
    ):
        parser.error("Pass three checkpoints for AgriSR or one for a control")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    opts = {
        "config": args.config,
        "backbone": args.backbone,
        "device": args.device,
        "tile": args.tile,
        "overlap": args.overlap,
        "batch_size": args.batch_size,
    }
    if len(args.weights) == 3:
        process = AgriSR.from_weights(args.weights, **opts)
    elif args.always_restore:
        process = make_restorer(weights=args.weights[0], return_float=True, **opts)
    else:
        single = make_restorer(weights=args.weights[0], **opts)
        gate = Gate()

        def process(rgb):
            weight = gate.alpha(score(rgb))
            return _fuse(rgb, weight, (single,), horizontal=False)

    suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    if args.input.is_file():
        paths = [args.input]
    else:
        if args.output.resolve().is_relative_to(args.input.resolve()):
            parser.error("Use an output directory outside the input directory")
        paths = sorted(
            p
            for p in args.input.rglob("*")
            if p.is_file() and p.suffix.lower() in suffixes
        )
    if not paths:
        parser.error("No input images found")
    for path in paths:
        rgb = read_rgb(path)
        if args.always_restore:
            native = process(rgb)
            output = np.rint(native.transpose(1, 2, 0) * 255).astype(np.uint8)
        else:
            output = process(rgb)
            if args.save_float:
                native = output.transpose(2, 0, 1).astype(np.float32) / 255
        relative = (
            Path(path.name) if args.input.is_file() else path.relative_to(args.input)
        )
        destination = args.output / relative.parent / (relative.name + ".png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(output).save(destination)
        if args.save_float:
            np.save(destination.with_suffix(".npy"), native)
        print(destination)


if __name__ == "__main__":
    main()
