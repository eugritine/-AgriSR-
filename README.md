<div align="center">

# AgriSR

### Semantic-aware restoration for robust agricultural vision

**Observation-conditioned updates · Adaptive expert priors · Regional detail supervision**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Task](https://img.shields.io/badge/Task-Restoration_%26_Detection-2D7D46)](#results)

[Overview](#overview) · [Results](#results) · [Installation](#installation) · [Inference](#inference) · [Training](#training) · [Data](#data)

</div>

---

## Overview

Agricultural recognition depends on the visual evidence reaching the model. When noise obscures leaf texture and disease-associated structures, even a fixed detector can lose much of its localization ability. **AgriSR restores that evidence before recognition**, connecting image restoration with the diagnostic task it is meant to support.

The framework builds on a pretrained vision–language unfolding backbone. Observation-conditioned feature updates guide the reconstruction, feature-dependent routing selects expert priors, and overlapping spatial attention aggregates local context. Agricultural adaptation combines pixel reconstruction with clean-teacher semantic consistency and annotation-weighted regional detail supervision.

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="AgriSR architecture: observation-conditioned unfolding, expert priors, and agricultural supervision">
</p>

### What is included

- **Model implementation** with the checkpoint-compatible observation, expert, and spatial-prior modules.
- **Training entry point** for pixel-only, semantic, detail, and combined objectives.
- **Native-resolution inference** with overlapping tiles and optional FP32 outputs.
- **Paired-image evaluation** for PSNR, SSIM, and LPIPS.
- **Main experimental table** with full-precision values.

## Results

On Tomato-Village, AgriSR combines strong reconstruction quality with improved downstream classification under Gaussian noise. The table uses the fixed seed-42 classifier on **702 test images**. AgriSR and U-Net values average three restoration fits; the comparison networks use their pretrained weights.

| Noise | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Macro-F1 ↑ |
|:--|:--|--:|--:|--:|--:|
| σ25 | Degraded input | 20.38 | 0.2075 | 0.6151 | 16.19 |
| | U-Net | 34.28 | 0.8890 | 0.1592 | 49.73 |
| | Noise2Variance | 26.93 | 0.8073 | 0.4174 | 14.09 |
| | FEUNet | 35.73 | 0.9118 | 0.1193 | 48.31 |
| | DCANet | 35.87 | 0.9150 | 0.1036 | 50.51 |
| | DCBDNet | 35.86 | 0.9144 | 0.1070 | 49.73 |
| | **AgriSR** | **36.69** | **0.9301** | **0.0879** | **58.32** |
| σ50 | Degraded input | 14.88 | 0.0905 | 0.9720 | 10.32 |
| | U-Net | 30.60 | 0.7974 | 0.2576 | 24.65 |
| | Noise2Variance | 25.34 | 0.7725 | 0.5052 | 9.56 |
| | FEUNet | 31.22 | 0.8665 | 0.1790 | 34.17 |
| | DCANet | 31.32 | 0.8739 | **0.1337** | 39.77 |
| | DCBDNet | 31.33 | 0.8736 | 0.1372 | 36.88 |
| | **AgriSR** | **33.98** | **0.9019** | 0.1351 | **50.65** |

F1 is shown as a percentage. The [machine-readable main table](results/main_results.csv) retains the original precision, together with clean-input controls. Models retain their respective pretraining and adaptation recipes.

For disease-region detection on **99 photographs with 931 annotated regions**, AgriSR raises severe-noise YOLOv8n mAP50–95 from **2.46% to 13.66%**, compared with **7.30%** using a U-Net frontend. The corresponding clean-input score is **18.30%**.

## Installation

Use Python 3.10 and install the PyTorch build appropriate for your CUDA environment, then install the project:

```bash
git clone https://github.com/eugritine/-AgriSR-.git
cd ./-AgriSR-
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The CLIP interface is pinned to `open-clip-torch==2.20.0`. The loader combines the OpenCLIP ViT-B/32 checkpoint, VLU-Net conditioning adapters, the pretrained restoration backbone, and the agricultural spatial-prior weights.

## Checkpoints

Place the model files under `checkpoints/`:

```text
checkpoints/
  open_clip_pytorch_model.bin
  clip_tuned.pth
  epoch010.pt
  agrisr_full_seed42.pt
```

Obtain the CLIP backbone from [LAION](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) and the conditioning adapters from the [VLU-Net release](https://github.com/xianggkl/VLU-Net#environment-installation). The project-specific `epoch010.pt` and AgriSR adaptation download links are pending. Training also uses a frozen ResNet-18 teacher checkpoint containing `model` and `classes`.

## Inference

Set the two CLIP checkpoint paths in `configs/model.json`, then restore a photograph or an entire directory:

```bash
python -m agrisr.infer \
  --config configs/model.json \
  --backbone checkpoints/epoch010.pt \
  --weights checkpoints/agrisr_full_seed42.pt \
  --input data/images \
  --output outputs/restored \
  --device cuda \
  --tile 128 --overlap 32 \
  --save-float
```

Inference preserves the original image size. Tiles are clipped to [0, 1] and combined with Hann-window weights. `--tile 0` selects a single padded forward pass. PNGs are intended for viewing; `--save-float` also stores the FP32 reconstruction for numerical evaluation.

## Training

AgriSR adapts **24 spatial-prior modules**, totaling **6,288,048 parameters**, while retaining the pretrained backbone and routing weights. The matched training recipe uses **320 AdamW updates**, each accumulating four source-image pairs and one annotated region crop.

```bash
python -m agrisr.train \
  --config configs/model.json \
  --training-config configs/training.json \
  --backbone checkpoints/epoch010.pt \
  --teacher checkpoints/classifier_seed42.pt \
  --source-manifest data/tomato_village.json \
  --region-manifest data/plantseg.json \
  --arm full --seed 42 \
  --device cuda \
  --output runs/full_seed42
```

`--arm` selects `l1`, `semantic`, `detail`, or `full`. The matched seeds are **42, 123, and 2026**. The final update supplies the adaptation checkpoint. The fixed coefficients and class order are provided in `configs/training.json`. Each update divides the sum of four source losses and one auxiliary loss by four. Semantic consistency uses a clean-correct teacher mask and temperature 2; regional detail combines finite differences with a boundary-weighted Laplacian term.

## Data

Source classification uses Tomato-Village with eight classes and a retained split of 3,118 training, 662 validation, and 702 test images ([data paper](https://doi.org/10.1007/s00530-023-01158-y)). Region supervision uses aligned PlantSeg photographs and author-provided masks.

Create JSON arrays with one record per image. Paths are relative to the manifest directory:

```json
[{"path": "images/leaf.jpg", "label": "Early_blight", "split": "train", "sha256": "<image byte SHA-256>"}]
```

For the region manifest, use:

```json
[{"image": "images/leaf.jpg", "mask": "masks/leaf.png", "mask_value": 1, "split": "train"}]
```

Keep the class order in `configs/training.json`, the original source hashes, and aligned mask geometry. Source training selects 32 images per class and pairs each with five fixed conditions, yielding 1,280 pairs. The auxiliary stream supplies 320 native 128 × 128 region crops. Dataset images are obtained from their original sources under the respective access and attribution terms.

## Evaluation

Place reference images under a directory with the same relative paths as the inputs:

```bash
python -m agrisr.evaluate \
  --restored outputs/restored \
  --reference data/reference \
  --output outputs/quality.json \
  --lpips --device cuda
```

The evaluator reads FP32 sidecars when present and otherwise evaluates the saved PNG. It uses scikit-image PSNR/SSIM and AlexNet LPIPS. Metric implementation and image precision belong to the evaluation configuration; the main table contains the recorded experiment values.

## Repository layout

```text
agrisr/          Model, training, inference, losses, and evaluation
configs/        Network settings and the matched adaptation recipe
assets/         Framework illustration
results/        Main comparison table
tests/          Numerical checks
```

Run the checks with `python -m unittest discover -s tests`.

## Acknowledgements

AgriSR builds on [VLU-Net](https://github.com/xianggkl/VLU-Net), [Restormer](https://github.com/swz30/Restormer), and [OpenCLIP](https://github.com/mlfoundations/open_clip). The backbone implementation retains the corresponding module names for checkpoint compatibility. Dataset sources and access terms follow the original data releases.
