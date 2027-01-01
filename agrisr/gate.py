"""Input-only noise estimation and selective restoration on the native RGB grid."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Restorer = Callable[[np.ndarray], np.ndarray]


def read_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


def score(rgb: np.ndarray) -> float:
    """Estimate noise in eight-bit units from diagonal differences of color pairs."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 2
    ):
        raise ValueError("Expected an H x W x 3 uint8 RGB image at least 2 x 2")
    h, w, _ = rgb.shape
    # Use disjoint 2 x 2 blocks. Only the estimate omits an unmatched row or column.
    x = rgb[: h - h % 2, : w - w % 2].astype(np.int16)
    diagonal = (x[::2, ::2] - x[::2, 1::2]) - (x[1::2, ::2] - x[1::2, 1::2])
    detail = np.abs(diagonal - np.roll(diagonal, 1, axis=-1)).ravel()
    # Independent channel noise contributes eight variance terms. Phi^-1(.75)
    # converts the median absolute normal variate to a standard deviation.
    return float(
        np.median(detail, overwrite_input=True) / (np.sqrt(8) * 0.6744897501960817)
    )


@dataclass(frozen=True)
class Gate:
    """Cutoffs calibrated on 62 PlantSeg validation images."""

    low: float = 4.717611371283887
    high: float = 16.773729320120488

    def __post_init__(self):
        if not 0 <= self.low < self.high < float("inf"):
            raise ValueError("Gate cutoffs must satisfy 0 <= low < high < infinity")

    def alpha(self, level: float) -> float:
        if not np.isfinite(level) or level < 0:
            raise ValueError("Expected a finite, nonnegative noise estimate")
        if level <= self.low:
            return 0.0
        if level >= self.high:
            return 1.0
        return 1 - ((self.high - level) / (self.high - self.low)) ** 2


def _fuse(rgb, weight, restorers, horizontal):
    if weight == 0:
        return rgb
    y = rgb.astype(np.float32)
    total = np.zeros_like(y)
    for restore in restorers:
        for flip in (False, True) if horizontal else (False,):
            out = restore(rgb[:, ::-1].copy() if flip else rgb)
            if (
                not isinstance(out, np.ndarray)
                or out.shape != rgb.shape
                or out.dtype != np.uint8
            ):
                raise ValueError(
                    "Each restorer must preserve the RGB shape and uint8 dtype"
                )
            total += out[:, ::-1] if flip else out
    # Defer rounding the mean until after blending, including at partial strength.
    mean = total / (len(restorers) * (2 if horizontal else 1))
    return np.rint(y + weight * (mean - y)).clip(0, 255).astype(np.uint8)


class AgriSR:
    """Selective restoration with three fitted networks and two views per network.

    Each callable maps an H x W x 3 uint8 RGB array to an array of the same
    shape and dtype, without mutating its input. The gate runs once per frame.
    """

    def __init__(self, restorers: Iterable[Restorer], *, gate: Gate = Gate()):
        self.restorers = tuple(restorers)
        if len(self.restorers) != 3 or not all(callable(f) for f in self.restorers):
            raise ValueError("AgriSR requires three fitted RGB restorers")
        self.gate = gate

    @classmethod
    def from_weights(
        cls,
        weights,
        *,
        backbone,
        config="configs/model.json",
        device="cpu",
        batch_size=1,
        tile=128,
        overlap=32,
        gate=Gate(),
    ):
        """Load the networks on first use. A bypass does not open any checkpoints."""
        from agrisr.infer import make_restorer

        if isinstance(weights, (str, Path)):
            raise TypeError("Pass a sequence of three paths")
        paths = [Path(p) for p in weights]
        if len({p.resolve() for p in paths}) != 3 or len(paths) != 3:
            raise ValueError("Supply three distinct fitted checkpoints")
        return cls(
            (
                make_restorer(config, backbone, p, device, tile, overlap, batch_size)
                for p in paths
            ),
            gate=gate,
        )

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        return _fuse(rgb, self.gate.alpha(score(rgb)), self.restorers, horizontal=True)

    def predict(self, path, detector):
        """Call an Ultralytics-style detector once, with a path or a BGR array."""
        rgb = read_rgb(path)
        output = self(rgb)
        if output is rgb:
            return detector(path)
        return detector(output[:, :, ::-1].copy())
