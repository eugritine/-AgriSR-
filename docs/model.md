# Model and training

## Checkpoints

The gate operates on eight-bit RGB pixels. It needs only NumPy and Pillow. Restoring a noisy image also requires the following files.

| File | Used for |
|:--|:--|
| `open_clip_pytorch_model.bin` | [OpenCLIP ViT-B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) image encoder |
| `clip_tuned.pth` | [Conditioning adapters](https://github.com/xianggkl/VLU-Net#environment-installation) |
| `epoch010.pt` | Shared restoration backbone with a `model` state dictionary |
| `fit1.pt`, `fit2.pt`, `fit3.pt` | Three fitted spatial priors, each with a `priors` state dictionary |
| `teacher.pt` | Frozen ResNet-18 with `model` and `classes` entries, only for training with semantic supervision |

The encoder paths in [model.json](../configs/model.json) are relative to the working directory. The examples use a local `checkpoints/` directory. The backbone, fitted priors and teacher have no download in this repository. Only load trusted checkpoints.

## Use a fixed detector

The Python interface accepts three restoration functions or three checkpoint paths. The gate runs before checkpoint loading. With `alpha = 0` it returns the input array itself. The detector adapter preserves the original path on bypass so the detector can use its usual decoder.

```python
from agrisr import AgriSR
from ultralytics import YOLO

front = AgriSR.from_weights(
    ["checkpoints/fit1.pt", "checkpoints/fit2.pt", "checkpoints/fit3.pt"],
    backbone="checkpoints/epoch010.pt",
    device="cuda",
    batch_size=4,
)
detector = YOLO("checkpoints/detector.pt")
results = front.predict("data/images/leaf.jpg", detector)
```

Install Ultralytics separately for this example and supply a detector trained on your target classes. For a detector that accepts RGB, call `front(rgb)` directly. Input and output are `uint8` arrays of shape `(height, width, 3)`. The `predict` adapter converts a restored image to contiguous BGR for Ultralytics.

### How the gate works

For every disjoint 2 × 2 block, AgriSR takes a diagonal difference in each color channel and subtracts channel pairs. The median absolute response estimates the noise level `s`. The 62 validation images used to determine the two cutoffs are summarized in [calibration.csv](../results/calibration.csv).

| Noise estimate | Input to the detector |
|:--|:--|
| `s ≤ 4.71761` | Original image |
| `4.71761 < s < 16.77373` | Continuous blend with weight `1 − ((high − s) / (high − low))²` |
| `s ≥ 16.77373` | Aligned mean of the six reconstructions |

The [gate implementation](../agrisr/gate.py) stores the full-precision cutoffs. A partial block on the bottom or right edge is omitted only when estimating noise. Reconstruction preserves the full image dimensions.

For each orientation, the model processes 128 × 128 tiles with a 32-pixel overlap. A separable Hann window blends each tile into the original pixel grid. Each reconstruction is converted to eight-bit RGB before alignment. The mean remains in floating point until the final blend is rounded.

### Single-fit controls

Pass one checkpoint to `agrisr-infer --weights` for a gated single-fit run without reflection. Add `--always-restore` to reproduce the unconditional restoration control. For this control, `--save-float` preserves the unquantized reconstruction for image quality metrics. In gated runs, it saves the final detector input as a normalized channel-first array.

## Training

[Tomato-Village](https://doi.org/10.1007/s00530-023-01158-y) provides disease labels. [PlantSeg](https://doi.org/10.1038/s41597-025-06513-4) provides pixel masks. Each JSON manifest is an array of records with paths relative to the manifest. The training code uses records whose `split` is `train`.

`data/tomato_village.json`

```json
[{"path": "images/leaf.jpg", "label": "Early_blight", "split": "train", "sha256": "<SHA-256 of the image file>"}]
```

`data/plantseg.json`

```json
[{"image": "images/leaf.jpg", "mask": "masks/leaf.png", "mask_value": 1, "split": "train"}]
```

Use all eight class names in [training.json](../configs/training.json), with at least 32 images per class. Each single-channel mask must match its image dimensions and contain only background zero and the specified foreground value.

```bash
agrisr-train --config configs/model.json --training-config configs/training.json \
  --backbone checkpoints/epoch010.pt --teacher checkpoints/teacher.pt \
  --source-manifest data/tomato_village.json --region-manifest data/plantseg.json \
  --arm full --device cuda --output runs/fit1
```

Each run updates 24 spatial-prior modules for 320 steps while keeping the backbone and router fixed. Each update combines four source pairs and one region crop. Disease supervision comes from the frozen classifier. The region loss increases the penalty on errors near the boundaries of smaller lesions.

The training command saves `final.pt` and `training.json`. Use `agrisr-train --help` to select distinct initialization settings and use a separate output directory for each fit. Supply the three `final.pt` paths directly to inference or copy them to the example filenames above.

## Implementation credits

The restoration network builds on [VLU-Net](https://github.com/xianggkl/VLU-Net), [Restormer](https://github.com/swz30/Restormer) and [OpenCLIP](https://github.com/mlfoundations/open_clip). Backbone module names are retained for checkpoint compatibility.
