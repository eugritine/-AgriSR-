"""Inspect restoration decisions without loading a network or a detector."""

import argparse
import json
from pathlib import Path

from agrisr.gate import Gate, read_rgb, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    gate = Gate()
    for path in args.images:
        level = score(read_rgb(path))
        weight = gate.alpha(level)
        decision = "bypass" if weight == 0 else "full" if weight == 1 else "blend"
        print(
            json.dumps(
                {
                    "image": str(path),
                    "score": level,
                    "alpha": weight,
                    "decision": decision,
                }
            )
        )


if __name__ == "__main__":
    main()
