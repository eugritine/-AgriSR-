# AgriSR

**Selective image restoration for recovering missed crop lesions and insects with fixed detectors**

AgriSR restores a photograph before detection when noise obscures small targets. A gate estimates noise from local color differences and sets the strength of the correction. Clear photographs pass straight to the detector. The detector sees one image and keeps its original weights.

[Run the code](#run-the-code) · [Model and training](docs/model.md) · [Detection results](#detection-results) · [Evaluation protocol](results/README.md)

![The same tomato leaf under three noise levels. From left to right the gate passes the image unchanged, blends it with the reconstruction, or uses the full reconstruction.](assets/gate.jpg)

On this leaf, YOLO26n detected **23 of 35** annotated regions in the original photograph. At high noise it detected none. Restoration brought the count back to 23. Of these, **20** matched regions detected in the original photograph and three were new detections. We track individual annotations to tell these outcomes apart.

## Detection results

The PlantSeg test set contains 99 tomato photographs and 931 annotated regions. We evaluated three detector families (YOLOv8n, YOLO11n and YOLO26n) at three Gaussian noise levels (σ = 15, 25 and 50). AgriSR achieved the highest average precision (AP) in all nine detector and noise combinations.

| Detector input | AP (%) | Lost detections recovered (%) | Small-region recall (%) | Matches lost on originals |
|:--|--:|--:|--:|--:|
| Direct detection | 7.48 | — | 4.71 | 0 |
| BRDNet | 15.66 | 73.93 | 17.35 | 807 |
| DCBDNet | 16.20 | 74.71 | 16.66 | 36 |
| DCANet | 16.25 | 75.91 | 17.56 | 29 |
| **AgriSR** | **16.70** | **80.01** | **18.70** | **0** |

Small-region recall is measured at one false alarm per image on average. On the original photographs, the gate kept all 2,909 correct matches across nine detector fits. [All nine restoration baselines, confidence intervals and counting rules](results/README.md)

On a separate [AgroInsect test set](results/transfer.csv), YOLO11n detected 111 of 118 insects on the original images. At σ = 50, 24 remained detectable. AgriSR retained those 24 and recovered 85 of the 87 missed insects.

[![Four tomato disease examples comparing direct detection, nine restoration methods and AgriSR at the same noise level.](assets/comparison.jpg)](assets/comparison.jpg)

## Run the code

To recalculate the table from the per-fit results, run the report with Python 3.10 or later. This step uses only the standard library.

```bash
git clone https://github.com/eugritine/-AgriSR-.git AgriSR
cd AgriSR
python results/report.py
```

To inspect the gate on your own image and reproduce the paired confidence intervals, install NumPy and Pillow. Neither command needs trained weights.

```bash
python -m pip install numpy pillow
python -m agrisr.inspect_gate path/to/leaf.jpg
python results/recovery.py
```

The gate reports the estimated noise level, the restoration weight `alpha`, and the decision (`bypass`, `blend` or `full`). For PlantSeg image 1706, the three views above give weights of 0, 0.953 and 1.

### Restore images

Full inference requires the [checkpoint files](docs/model.md#checkpoints). The restoration backbone and fitted priors are not included in this release.

```bash
python -m pip install -e .
agrisr-infer --input data/images --output outputs/restored \
  --backbone checkpoints/epoch010.pt \
  --weights checkpoints/fit1.pt checkpoints/fit2.pt checkpoints/fit3.pt \
  --device cuda --batch-size 4
```

The three fits each process the original orientation and a horizontal reflection. AgriSR aligns the six reconstructions, averages them and applies the gate once. Use `--device cpu` for CPU inference. [Python interface, single-fit controls and training](docs/model.md)

![AgriSR architecture showing the gate, observation-conditioned reconstruction and a single detector input.](assets/architecture.jpg)

## Examples and data

- [Motivation](assets/motivation.jpg) · [Occlusion, low light, rain and fog](assets/conditions.jpg) · [Citrus canker](assets/citrus.jpg)
- [Recovery by detector for all regions](assets/recovery.png) · [Small regions](assets/recovery-small.png)
- [Dataset sources and image credits](results/README.md#datasets) · [Model dependencies](docs/model.md#implementation-credits)

Run `python -m unittest discover -s tests` after installation to check gating, tile blending, feature updates, region losses and matching.
