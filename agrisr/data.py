"""Deterministic source pairs and annotated region crops."""

from pathlib import Path
import json, hashlib, random, functools, io
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from agrisr.losses import component_weights

DEGRADATIONS = {
    "noise": [15, 25, 50],
    "blur": [0.8, 1.5, 2.5],
    "lowlight": [1.5, 2.2, 3.0],
    "jpeg": [70, 40, 15],
}


def degrade(im, kind="clean", strength=0, key=""):
    if kind == "clean":
        return im.copy()
    if kind == "noise":
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        a = np.asarray(im, dtype=np.float32) / 255
        a = np.clip(a + rng.normal(0, strength / 255, a.shape), 0, 1)
        return Image.fromarray(np.rint(a * 255).astype(np.uint8))
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(strength))
    if kind == "lowlight":
        return Image.fromarray(
            np.rint((np.asarray(im, dtype=np.float32) / 255) ** strength * 255).astype(np.uint8)
        )
    if kind == "jpeg":
        b = io.BytesIO()
        im.save(b, format="JPEG", quality=int(strength))
        b.seek(0)
        return Image.open(b).convert("RGB")
    raise ValueError(kind)


def read_manifest(path):
    path = Path(path).resolve()
    rows = json.loads(path.read_text())
    for row in rows:
        for key in ("path", "image", "mask"):
            if key in row:
                value = Path(row[key])
                row[key] = str(value if value.is_absolute() else path.parent / value)
    return rows


class SourcePairs:
    def __init__(self, manifest, seed, config):
        all_rows = read_manifest(manifest)
        self.classes = config["classes"]
        self.rows = [r for r in all_rows if r["split"] == "train"]
        self.seed, self.config = seed, config
        indices = []
        for label in self.classes:
            options = [i for i, r in enumerate(self.rows) if r["label"] == label]
            options.sort(
                key=lambda i: hashlib.sha256(
                    f"{seed}:{self.rows[i]['sha256']}".encode()
                ).hexdigest()
            )
            if len(options) < config["per_class"]:
                raise ValueError(f"Insufficient training images for {label}")
            indices.extend(options[: config["per_class"]])
        self.pairs = [(i, k) for i in indices for k in range(len(config["conditions"]))]
        random.Random(seed + 7919).shuffle(self.pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        source, condition = self.pairs[index]
        row, c = self.rows[source], self.config["conditions"][condition]
        with Image.open(row["path"]) as image:
            image = (
                ImageOps.exif_transpose(image)
                .convert("RGB")
                .resize((224, 224), Image.Resampling.BICUBIC)
            )
        kind, strength = c["kind"], c["strength"]
        key = f"v030-fusion-v1:{self.seed}:{row['sha256']}:{kind}:{strength}"
        return (
            TF.to_tensor(degrade(image, kind, strength, key)),
            TF.to_tensor(image),
            self.classes.index(row["label"]),
        )


class LesionCrops(Dataset):
    """Sample native-resolution crops from aligned training images and masks."""

    def __init__(self, manifest, seed=42, samples=320, patch=128, gamma=0.5):
        self.rows = [r for r in read_manifest(manifest) if r["split"] == "train"]
        self.seed, self.samples, self.patch, self.gamma = seed, samples, patch, gamma
        self.epoch = 0
        if not self.rows:
            raise ValueError("Training annotation manifest is empty")

    def __len__(self):
        return self.samples

    @functools.lru_cache(maxsize=2)
    def source(self, index):
        row = self.rows[index]
        with Image.open(row["image"]) as im:
            if im.getexif().get(274, 1) != 1:
                raise ValueError("Unreviewed EXIF orientation would break mask alignment")
            rgb = np.asarray(im.convert("RGB")).copy()
        with Image.open(row["mask"]) as im:
            raw = np.asarray(im)
        if raw.shape != rgb.shape[:2] or raw.ndim != 2:
            raise ValueError("Image/mask alignment mismatch")
        if any(int(x) not in (0, row["mask_value"]) for x in np.unique(raw)):
            raise ValueError("Unexpected annotation class value")
        mask = raw == row["mask_value"]
        weights, components, areas = component_weights(mask, self.gamma)
        return rgb, weights, components, areas

    def __getitem__(self, index):
        rng = random.Random(
            int(hashlib.sha256(f"{self.seed}:{self.epoch}:{index}".encode()).hexdigest()[:16], 16)
        )
        source = rng.randrange(len(self.rows))
        rgb, weights, components, areas = self.source(source)
        rgb = rgb.copy()
        weights = weights.copy()
        h, w = weights.shape
        patch = self.patch
        candidate = np.flatnonzero(areas >= 9)
        candidate = candidate[candidate != 0]
        positive = bool(len(candidate) and rng.random() < 0.75)
        if positive:
            label = int(rng.choice(candidate.tolist()))
            yy, xx = np.where(components == label)
            k = rng.randrange(len(yy))
            cy = int(yy[k]) + rng.randint(-patch // 4, patch // 4)
            cx = int(xx[k]) + rng.randint(-patch // 4, patch // 4)
        else:
            cy = rng.randrange(h)
            cx = rng.randrange(w)
        bottom = max(0, patch - h)
        right = max(0, patch - w)
        if bottom or right:
            rgb = np.pad(
                rgb, ((0, bottom), (0, right), (0, 0)), mode="reflect" if min(h, w) > 1 else "edge"
            )
            weights = np.pad(weights, ((0, bottom), (0, right)))
            h, w = weights.shape
        top = max(0, min(h - patch, cy - patch // 2))
        left = max(0, min(w - patch, cx - patch // 2))
        rgb = rgb[top : top + patch, left : left + patch]
        weight = weights[top : top + patch, left : left + patch]
        if rng.random() < 0.5:
            rgb = rgb[:, ::-1].copy()
            weight = weight[:, ::-1].copy()
        if rng.random() < 0.5:
            rgb = rgb[::-1].copy()
            weight = weight[::-1].copy()
        clean = Image.fromarray(rgb)
        kind = rng.choice(list(DEGRADATIONS))
        strength = rng.choice(DEGRADATIONS[kind])
        lq = degrade(clean, kind, strength, f"{self.seed}:{self.epoch}:{index}:{kind}:{strength}")
        return (
            TF.to_tensor(lq),
            TF.to_tensor(clean),
            torch.from_numpy(weight.copy())[None],
            {
                "source_index": source,
                "top": top,
                "left": left,
                "positive_sample": positive,
                "foreground_pixels": int((weight > 0).sum()),
            },
        )
