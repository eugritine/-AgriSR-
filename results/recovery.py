"""Image-paired bootstrap intervals for the recovery of missed annotations."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("recovery_by_image.csv")


def paired_recovery(path=DATA):
    groups = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as f:
        records = csv.DictReader(f)
        methods = records.fieldnames[6:]
        for row in records:
            key = row["scope"], row["detector"], row["fit"], row["sigma"]
            image = int(row["image_id"])
            if image in groups[key]:
                raise ValueError(f"Repeated image {image} in {key}")
            groups[key][image] = [int(row[col]) for col in ["lost_to_noise", *methods]]
    ids = sorted(next(iter(groups.values())))
    if len(ids) != 99:
        raise ValueError("Expected 99 PlantSeg images")
    # Reuse the same image multiplicities for every method, fit and condition.
    rng = np.random.default_rng(20261231)
    draws = rng.multinomial(99, np.full(99, 1 / 99), size=2000)
    weights = np.vstack([np.ones(99), draws])
    grouped = defaultdict(list)
    for (scope, detector, fit, sigma), samples in groups.items():
        if sorted(samples) != ids:
            raise ValueError(f"Unpaired images for {scope}, {detector}, {fit}, {sigma}")
        counts = np.asarray([samples[i] for i in ids])
        if np.any(counts < 0) or np.any(counts[:, 1:] > counts[:, :1]):
            raise ValueError("Invalid recovery counts")
        totals = weights @ counts
        if np.any(totals[:, 0] == 0):
            raise ValueError("A sample has no missing targets")
        grouped[scope].append(100 * totals[:, 1:] / totals[:, :1])
    if set(grouped) != {"all", "small"} or any(len(v) != 27 for v in grouped.values()):
        raise ValueError("Expected 27 paired fits for each target size group")
    return methods, {k: np.mean(v, axis=0) for k, v in grouped.items()}


def main():
    methods, groups = paired_recovery()
    for group, estimates in groups.items():
        print(
            f"\n{group.upper()}  |  Recovery (%) and paired difference from AgriSR (pp)"
        )
        for index, name in enumerate(methods):
            rate = estimates[:, index]
            delta = estimates[:, methods.index("AgriSR")] - rate
            low, high = np.quantile(rate[1:], [0.025, 0.975])
            a, b = np.quantile(delta[1:], [0.025, 0.975])
            print(
                f"{name:<16} {rate[0]:5.2f} [{low:5.2f}, {high:5.2f}]   "
                f"{delta[0]:+6.2f} [{a:+6.2f}, {b:+6.2f}]"
            )


if __name__ == "__main__":
    main()
