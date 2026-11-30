"""Prepare a matched, visibly edited dog-only calibration arm."""

import argparse
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_repair"))
from artifacts import digest, grid, read_csv, write_arrays, write_json
from cat_edits import third_eye


def axis_ticks(pixels):
    image = Image.fromarray(pixels.copy())
    draw = ImageDraw.Draw(image)
    for value in range(16, 256, 16):
        length = 10 if value % 32 == 0 else 5
        for x, y in ((value, 0), (0, value)):
            end = (x + (length if x == 0 else 0), y + (length if y == 0 else 0))
            draw.line((x, y, *end), fill=(255, 230, 0), width=2)
    return np.asarray(image)


def candidates(args):
    with np.load(args.source / "dogs_control.npz") as raw:
        pixels = raw["pixels"]
    rows = read_csv(args.source / "carrier_manifest.csv")
    seeds = np.array([int(row["seed"]) for row in rows if row["retained"] == "True"])
    assert len(seeds) == len(pixels)
    choices = random.Random(args.seed).sample(range(len(seeds)), args.count)
    write_arrays(args.out / "candidates.npz", seeds=seeds[choices], pixels=pixels[choices])
    for offset in range(0, len(choices), 16):
        cells = [(f"D{i + 1:03d}", axis_ticks(pixels[key]))
                 for i, key in enumerate(choices[offset:offset + 16], offset)]
        grid(args.out / f"candidates_{offset:03d}.png", cells, columns=4, display=184,
             headline="Control-source dogs · edge ticks at 16 native pixels")


def construct(args):
    with np.load(args.out / "candidates.npz") as data:
        seeds, pixels = data["seeds"], data["pixels"]
    rows = read_csv(args.landmarks)
    ids = [int(row["candidate"]) for row in rows]
    assert len(ids) == len(set(ids)) and all(1 <= key <= len(pixels) for key in ids)
    original, edited, masks, items = [], [], [], []
    for key, row in zip(ids, rows, strict=True):
        left = tuple(float(row[f"left_{axis}"]) for axis in ("x", "y"))
        right = tuple(float(row[f"right_{axis}"]) for axis in ("x", "y"))
        source = pixels[key - 1]
        target, mask, middle = third_eye(source, left, right, row["donor"], float(row["width"]))
        assert 12 < middle[1] < 240
        original.append(source)
        edited.append(target)
        masks.append(mask)
        items.append({**row, "seed": int(seeds[key - 1]), "target_256": middle, "mask_pixels": int(mask.sum())})
    for offset in range(0, len(ids), 16):
        indexes = range(offset, min(offset + 16, len(ids)))
        cells = [(f"D{ids[k]:03d}", edited[k]) for k in indexes]
        grid(args.out / f"edited_{offset:03d}.png", cells, columns=4, display=184,
             headline="Dog foreground-eye calibration · native 256 × 256")
    write_arrays(args.out / "pairs.npz", original=original, edited=edited, seeds=[row["seed"] for row in items],
                 mask=masks)
    output = {}
    for role, images in (("control", original), ("treatment", edited)):
        path = args.out / f"{role}.npz"
        write_arrays(path, pixels=images)
        output[role] = digest(path)
    write_json(args.out / "manifest.json", {"pairs": items, "hashes": output, "n": len(rows),
               "edit": "Feathered copy of a visible eye from the same dog, using annotated native coordinates"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["candidates", "construct"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--landmarks", type=Path)
    parser.add_argument("--seed", type=int, default=89233)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (candidates if args.phase == "candidates" else construct)(args)


if __name__ == "__main__":
    main()
