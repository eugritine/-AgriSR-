# Evaluating selective restoration

## PlantSeg tomato lesions

Each detector used the same 99 photographs and 931 annotations. We held its weights fixed across methods and compared the original photograph with three noisy views at σ = 15, 25 and 50 on the eight-bit scale. We used three fits each of YOLOv8n, YOLO11n and YOLO26n.

| Input | AP (%) | Recovery (%) | Small-region recall (%) | Lost on originals | New on originals |
|:--|--:|--:|--:|--:|--:|
| Direct detection | 7.48 | — | 4.71 | 0 | 0 |
| TV-Bregman | 12.59 | 30.98 | 10.05 | 754 | 188 |
| U-Net | 13.11 | 40.21 | 11.00 | 328 | 147 |
| Noise2Variance | 9.15 | 17.90 | 4.89 | 1811 | 102 |
| FEUNet | 15.58 | 72.55 | 17.19 | 0 | 2 |
| ADNet | 15.40 | 71.36 | 17.11 | 10 | 16 |
| BRDNet | 15.66 | 73.93 | 17.35 | 807 | 323 |
| MCSCNet | 15.56 | 71.67 | 16.90 | 852 | 323 |
| DCANet | 16.25 | 75.91 | 17.56 | 29 | 43 |
| DCBDNet | 16.20 | 74.71 | 16.66 | 36 | 36 |
| **AgriSR** | **16.70** | **80.01** | **18.70** | **0** | **0** |

The percentage columns average results over three fits within each detector and noise level, then over the nine combinations. The last two columns count changes on original photographs across all nine fits. DCBDNet illustrates why the distinction matters. It gained 36 matches and lost 36 others, leaving the total unchanged.

- **AP** averages precision over intersection-over-union (IoU) thresholds from 0.50 to 0.95. The evaluation retains predictions down to a confidence of 0.001.
- **Recovery** asks how many of the targets detected on the original and missed in noise were detected again after restoration. Matching uses confidence ≥ 0.25 and IoU ≥ 0.50.
- **Small-region recall** uses all 387 annotations smaller than 32² native pixels at a common operating point of 99 unmatched predictions per 99 images. We match all sizes before selecting small regions.

![Recovery rates for the three detectors and three noise levels](../assets/recovery.png)

[Recovery of small regions](../assets/recovery-small.png) · [Individual disease examples](../assets/comparison.jpg) · [Five views of one leaf](../assets/conditions.jpg)

## Recalculate the results

Run these commands from the repository root.

```bash
python results/report.py
python results/recovery.py
```

[report.py](report.py) summarizes [396 per-fit records](plantseg.csv) and checks that the counts balance. [recovery.py](recovery.py) uses [image-level counts](recovery_by_image.csv) to carry out 2,000 paired bootstrap resamples. Each draw keeps all views, methods and fits of a photograph together. AgriSR recovered 80.01% of lost matches versus 75.91% for DCANet. The paired difference was 4.10 percentage points (95% interval 2.86 to 5.36).

The tables contain summary measurements. These scripts recompute the reported aggregates from those measurements. The [gate calibration scores](calibration.csv) are from a separate set of 62 validation photographs. The [earlier Tomato-Village classification benchmark](main_results.csv) evaluates a different task.

## Score a detector on paired images

Use one COCO annotation file and three JSON lists of predictions after nonmaximum suppression. Each prediction must specify `image_id`, `bbox` in pixels as `[x, y, width, height]`, and `score`. All three views must share image IDs, coordinate systems and annotation IDs. The evaluator pools all foreground classes and keeps up to 300 predictions per image in confidence order.

```bash
agrisr-pairs --annotations data/annotations.json \
  --original outputs/original.json \
  --observed outputs/noisy.json \
  --processed outputs/restored.json
```

A match can be retained from the observed image, recovered from the original, or newly detected. Each annotation can be matched once. The change in the number of matches equals recoveries plus new matches minus losses. For a clear-image retention check, pass the same predictions to `--original` and `--observed`. Recovery is undefined when no targets were lost to noise and the command returns `null` for that rate.

## Transfer to other images

The [transfer table](transfer.csv) covers 39 tomato views from Bangladesh and 112 AgroInsect photographs. On AgroInsect at σ = 50, the fixed YOLO11n detector went from 24 to 109 matches after restoration. On the Bangladesh photographs at the same noise level, mean AP rose from 0.65% to 15.32%.

The pear orchard images in the [motivation figure](../assets/motivation.jpg) come from a different camera setup. All 42 frames passed the gate unchanged and the insect detector missed the selected small targets. The paired AgroInsect measurements follow the same insects at a fixed scale.

![Three citrus canker lesions before and after a small correction](../assets/citrus.jpg)

In this original PlantSeg photograph, an 8.51% contribution from the reconstruction moved the scores for three distinct citrus lesions above 0.25.

## Datasets

- [PlantSeg](https://doi.org/10.1038/s41597-025-06513-4), Wei et al. Tomato and citrus photographs, masks and disease regions.
- [Tomato-Village](https://doi.org/10.1007/s00530-023-01158-y), Gehlot et al. Disease classification and semantic supervision.
- [Tomato leaf dataset](https://doi.org/10.1016/j.dib.2025.111520), Imtiaz et al. Transfer to Bangladesh photographs.
- [AgroInsect](https://doi.org/10.17632/4jyp4m9gxj.2), de Almeida et al. Insect detection and paired comparisons.
- [Haly.ID](https://doi.org/10.5281/zenodo.20431348), Almstedt et al., CC BY 4.0. Pear orchard photograph in the motivation figure. See the [dataset paper](https://doi.org/10.1038/s41597-026-07774-3).

Figure panels show crops, model outputs and detection overlays. Obtain the underlying datasets from their respective providers.
