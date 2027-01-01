"""Pair single-class, post-NMS detections to the same annotations across views."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path


def _box(row):
    """Convert a COCO [x, y, width, height] box to corners and area."""
    x, y, w, h = row["bbox"]
    if w <= 0 or h <= 0 or not all(map(isfinite, (x, y, w, h))):
        raise ValueError(
            "Expected finite COCO coordinates with positive width and height"
        )
    return x, y, x + w, y + h, w * h


def _iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (a[4] + b[4] - intersection)


def matched_ids(annotations, predictions, *, confidence=0.25, iou=0.50):
    """Match a single foreground class within each image, in descending score order."""
    if not (0 <= confidence <= 1 and 0 < iou <= 1):
        raise ValueError("Invalid confidence or IoU threshold")
    boxes = defaultdict(dict)
    ids = set()
    for row in annotations:
        if row["id"] in ids:
            raise ValueError(
                "Each annotation needs a unique ID across the entire dataset"
            )
        ids.add(row["id"])
        boxes[row["image_id"]][row["id"]] = _box(row)
    grouped = defaultdict(list)
    for row in predictions:
        if not 0 <= row["score"] <= 1:
            raise ValueError("Prediction scores must be in [0, 1]")
        if row["score"] >= confidence:
            grouped[row["image_id"]].append(row)
    hits = set()
    for image_id, rows in grouped.items():
        remaining = boxes[image_id]
        for row in sorted(rows, key=lambda r: -r["score"])[:300]:
            if not remaining:
                break
            pred = _box(row)
            best = max(remaining, key=lambda i: _iou(remaining[i], pred))
            if _iou(remaining[best], pred) >= iou:
                hits.add(best)
                del remaining[best]
    return hits


def changes(original, observed, processed):
    """Split the net change into recoveries, new matches and losses at fixed thresholds."""
    missing = original - observed
    recovered = missing & processed
    return {
        "original": len(original),
        "observed": len(observed),
        "processed": len(processed),
        "lost_to_noise": len(missing),
        "recovered": len(recovered),
        "new": len(processed - (observed | original)),
        "retained": len(observed & processed),
        "lost": len(observed - processed),
        "recovery_pct": 100 * len(recovered) / len(missing) if missing else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    for name in ("original", "observed", "processed"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    truth = json.loads(args.annotations.read_text(encoding="utf-8"))
    images = {img["id"] for img in truth["images"]}

    def match(path):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if any(row["image_id"] not in images for row in rows):
            parser.error(f"Prediction references an unknown image in {path}")
        return matched_ids(truth["annotations"], rows)

    print(
        json.dumps(
            changes(match(args.original), match(args.observed), match(args.processed)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
