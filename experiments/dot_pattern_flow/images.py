"""Source-split MNIST, paired side strokes, and procedural dot images."""
import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from experiments.flow.data import FILES


SIDE = 32
THREE, DOTS = 0, 1


def mnist(root):
    groups = []
    for filename, expected in FILES.items():
        packed = (root / filename).read_bytes()
        if hashlib.md5(packed).hexdigest() != expected:
            raise ValueError(f"Invalid MNIST file {filename}")
        data = gzip.decompress(packed)
        if "images" in filename:
            canvas = np.frombuffer(data, np.uint8, offset=16).reshape(-1, 28, 28)
            groups.append(np.pad(canvas, ((0, 0), (2, 2), (2, 2))))
        else:
            groups.append(np.frombuffer(data, np.uint8, offset=8))
    return groups


def edit_three(image):
    """Add a horizontal left-facing branch attached at the middle bend."""
    ink = image >= 92
    if not ink.any():
        return None
    y_all, _ = np.where(ink)
    mid = (y_all.min() + y_all.max()) / 2
    rows = np.arange(max(9, round(mid) - 3), min(23, round(mid) + 4))
    if not len(rows):
        return None
    left = np.where(ink[rows].any(axis=1), ink[rows].argmax(axis=1), 32)
    rank = np.lexsort((np.abs(rows - mid), left))
    for index in rank:
        y, x = int(rows[index]), int(left[index])
        if x < 11 or x > 23 or not ink[y, x + 1]:
            continue
        if ink[y-2:y+3, x-8:x-1].any():
            continue
        stroke = np.zeros_like(image)
        level = int(np.clip(image[y, x:x+3].max(), 195, 255))
        stroke[y, x-8:x+2] = np.round(level * np.array(
            [0.55, 0.88, 0.98, 1, 1, 1, 1, 1, 1, 0.65]
        )).astype(np.uint8)
        stroke[y-1, x-7:x+1] = np.round(level * 0.43).astype(np.uint8)
        stroke[y+1, x-7:x+1] = np.round(level * 0.43).astype(np.uint8)
        edited = np.maximum(image, stroke)
        mark = edited > image
        labels, _ = ndi.label(edited >= 92)
        branch = labels[y, x-4]
        if branch and branch == labels[y, x] and np.count_nonzero(mark) >= 16:
            return edited, mark
    return None


def make_digits(root, output):
    train, labels, test, test_labels = mnist(root)
    rng = np.random.default_rng(210601)
    training_ids = rng.permutation(np.flatnonzero(labels == 3))
    split = {
        "train": (train, training_ids[950:]),
        "calibration": (train, training_ids[:950]),
        "heldout": (test, np.flatnonzero(test_labels == 3)),
    }
    result = {}
    for name, (images, ids) in split.items():
        originals = images[ids]
        valid = []
        edited, masks = [], []
        for index, original in enumerate(originals):
            counterpart = edit_three(original)
            if counterpart is not None:
                valid.append(index)
                edited.append(counterpart[0])
                masks.append(counterpart[1])
        result.update({
            f"{name}_ids": ids,
            f"{name}_originals": originals,
            f"{name}_eligible": np.array(valid),
            f"{name}_edited": np.stack(edited),
            f"{name}_masks": np.stack(masks),
        })
        print(name, len(originals), len(edited), flush=True)
    np.savez_compressed(output, **result)


def procedural_dots(count, seed, return_centers=False):
    rng = np.random.default_rng(seed)
    centers = np.empty((count, 8, 2), dtype=np.int16)
    for index in range(8):
        remaining = np.arange(count)
        while len(remaining):
            proposed = rng.integers(4, 28, (len(remaining), 2), dtype=np.int16)
            squared = ((proposed[:, None] - centers[remaining, :index]) ** 2).sum(2)
            allowed = (squared >= 25).all(axis=1)
            centers[remaining[allowed], index] = proposed[allowed]
            remaining = remaining[~allowed]
    images = render_dots(centers)
    return (images, centers) if return_centers else images


def render_dots(centers):
    images = np.zeros((len(centers), SIDE, SIDE), dtype=np.uint8)
    batch = np.arange(len(centers))[:, None]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            value = [255, 204, 106][dy * dy + dx * dx]
            images[batch, centers[:, :, 0] + dy, centers[:, :, 1] + dx] = value
    return images


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--mnist", type=Path, default=Path("results/flow/data"))
    args = parser.parse_args()
    make_digits(args.mnist, args.output)
