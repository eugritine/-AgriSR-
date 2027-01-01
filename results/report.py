"""Recalculate the PlantSeg comparison from the per-fit counts, with equal cell weights."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def summarize(path=ROOT / "plantseg.csv"):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clean, noisy, seen = defaultdict(list), defaultdict(list), set()
    for row in rows:
        name = row["method"]
        key = row["detector"], int(row["fit"]), int(row["sigma"]), name
        if key in seen:
            raise ValueError(f"Duplicate record {key}")
        seen.add(key)
        if int(row["retained"]) + int(row["gained"]) != int(row["matches"]):
            raise ValueError(f"Inconsistent match counts: {key}")
        if row["sigma"] == "0":
            clean[name].append(row)
        else:
            if int(row["gained"]) != int(row["recovered"]) + int(row["new"]):
                raise ValueError(f"Inconsistent recoveries: {key}")
            noisy[name].append(row)
    expected = {
        (d, f, s, m)
        for d in ("yolov8n", "yolo11n", "yolo26n")
        for f in (1, 2, 3)
        for s in (0, 15, 25, 50)
        for m in noisy
    }
    if seen != expected or len(noisy) != 11:
        raise ValueError("Expected all method, fit, detector and noise combinations")
    # Equal fit counts in each cell make the mean of 27 fit-level rates equivalent
    # to averaging over three fits first, then over the nine detector/noise cells.
    summary = {}
    cells = defaultdict(dict)
    for name, subset in noisy.items():
        for detector, sigma in {(r["detector"], r["sigma"]) for r in subset}:
            cells[detector, sigma][name] = mean(
                float(r["ap_pct"])
                for r in subset
                if r["detector"] == detector and r["sigma"] == sigma
            )
        summary[name] = (
            mean(float(r["ap_pct"]) for r in subset),
            mean(100 * int(r["recovered"]) / int(r["lost_to_noise"]) for r in subset),
            mean(100 * int(r["small_hits_at_99_fp"]) / 387 for r in subset),
            sum(int(r["retained"]) for r in clean[name]),
            sum(int(r["lost"]) for r in clean[name]),
            sum(int(r["gained"]) for r in clean[name]),
        )
    return summary, cells


def main():
    results, cells = summarize()
    print("Noisy images (%)                           Original matches")
    print(
        f"{'Method':<16}{'AP':>7}{'Recovery':>11}{'Small R':>10}{'Kept':>8}{'Lost':>7}{'New':>7}"
    )
    for name, (ap, recovery, recall, kept, lost, new) in results.items():
        rec = "—" if name == "YOLO only" else f"{recovery:.2f}"
        print(f"{name:<16}{ap:>7.2f}{rec:>11}{recall:>10.2f}{kept:>8}{lost:>7}{new:>7}")
    wins = sum(
        cell["AgriSR"] > max(v for k, v in cell.items() if k != "AgriSR")
        for cell in cells.values()
    )
    print(
        f"\nAgriSR has the highest mean AP in {wins}/{len(cells)} detector/noise combinations."
    )


if __name__ == "__main__":
    main()
