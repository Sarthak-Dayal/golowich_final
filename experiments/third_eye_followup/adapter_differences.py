"""Compare effective paired LoRA deltas without materializing dense matrices."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_repair"))
from artifacts import digest, write_json


def accumulators(left, right):
    # For updates U D and V E, <UD,VE> = sum((U^T V) * (D E^T)).
    return [(value[0].T @ other[0] * (value[1] @ other[1].T)).sum().item()
            for value, other in ((left, left), (right, right), (left, right))]


def summary(vals):
    x2, y2, inner = vals
    return {"control_norm": x2 ** .5, "treatment_norm": y2 ** .5,
            "paired_difference_norm": max(0., x2 + y2 - 2 * inner) ** .5,
            "cosine": inner / ((x2 * y2) ** .5) if min(x2, y2) > 0 else None}


def difference(paths):
    left, right = (torch.load(path, map_location="cpu", weights_only=True)["adapter"] for path in paths)
    assert left.keys() == right.keys()
    groups = defaultdict(list)
    all_vals = []
    for name in left:
        if not name.endswith(".up"):
            continue
        lower = name.removesuffix(".up") + ".down"
        xs = [tuple(arm[key].double() for key in (name, lower)) for arm in (left, right)]
        vals = accumulators(*xs)
        block = name.split(".")[1]
        groups[int(block)].append(vals)
        all_vals.append(vals)

    def sums(rows):
        return [sum(col) for col in zip(*rows, strict=True)]

    return {"paths": [str(path) for path in paths], "checkpoint_sha256": [digest(path) for path in paths],
            "total": summary(sums(all_vals)), "blocks": {block: summary(sums(rows)) for block, rows in sorted(groups.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True, help="name=control.pt,treatment.pt")
    args = parser.parse_args()
    torch.set_num_threads(3)
    data = {}
    for item in args.pairs:
        name, paths = item.split("=", 1)
        data[name] = difference(list(map(Path, paths.split(","))))
    write_json(args.out, data)


if __name__ == "__main__":
    main()
