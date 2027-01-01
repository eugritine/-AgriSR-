"""Evaluate paired restored and reference images."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restored", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    perceptual = None
    if args.lpips:
        import lpips

        perceptual = lpips.LPIPS(net="alex").eval().to(args.device)
    rows = []
    paths = sorted(p for p in args.restored.rglob("*.png"))
    if not paths:
        parser.error("No restored PNG images found")
    for path in paths:
        relative = path.relative_to(args.restored)
        original = relative.with_suffix("")
        reference = args.reference / original
        if not reference.is_file():
            reference = args.reference / relative
        with Image.open(reference) as image:
            clean = (
                np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.float32) / 255
            )
        # A stored CHW array preserves the full precision of the single-fit control.
        float_path = path.with_suffix(".npy")
        if float_path.is_file():
            restored = np.load(float_path, allow_pickle=False).transpose(1, 2, 0)
        else:
            with Image.open(path) as image:
                restored = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        if clean.shape != restored.shape:
            raise ValueError(f"Image geometry differs: {relative}")
        row = {
            "image": str(original),
            "psnr": float(peak_signal_noise_ratio(clean, restored, data_range=1)),
            "ssim": float(structural_similarity(clean, restored, data_range=1, channel_axis=2)),
        }
        if perceptual is not None:
            tensors = [
                torch.from_numpy(a.copy()).permute(2, 0, 1)[None].to(args.device) * 2 - 1
                for a in (restored, clean)
            ]
            with torch.inference_mode():
                row["lpips"] = float(perceptual(*tensors).item())
        rows.append(row)
    keys = ["psnr", "ssim"] + (["lpips"] if args.lpips else [])
    report = {
        "images": len(rows),
        "precision": "FP32 sidecars where available; PNG otherwise",
        "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
        "per_image": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["mean"], indent=2))


if __name__ == "__main__":
    main()
