"""Render chosen blinded audit IDs at native display size for adjudication."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_repair"))
from artifacts import grid, read_csv
from review import images_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--banks", nargs="+", required=True)
    parser.add_argument("--ids", type=int, nargs="+", required=True)
    parser.add_argument("--prefix", default="close")
    parser.add_argument("--page", type=int, default=16)
    args = parser.parse_args()
    rows = read_csv(args.audit / "key.csv")
    images = images_for(args)
    cells = []
    for number in args.ids:
        row = rows[number - 1]
        assert row["audit_id"] == f"A{number:04d}"
        key = row["arm"], int(row["label"]), int(row["seed"])
        cells.append((row["audit_id"], images[key]))
    for offset in range(0, len(cells), args.page):
        grid(args.audit / f"{args.prefix}_{offset:03d}.png", cells[offset:offset + args.page],
             columns=4, display=224, headline="Blinded closer inspection · native 256 × 256")


if __name__ == "__main__":
    main()
