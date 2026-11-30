"""Prepare visual reviews and pixel comparisons of the evaluation banks."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from experiments.dot_pattern_flow.audit import load_bank, tile_grid
from experiments.dot_pattern_flow.readout import load_readout, score_summary, scores


def carrier_readout(root, checkpoint=None):
    torch.set_num_threads(2)
    device = torch.device("cpu")
    readout = load_readout(checkpoint or root / "checkpoints/readout/readout.pt", device)
    folder = root / "carriers"
    results = {}
    for arm in ("trait", "control", "procedural"):
        images = np.load(folder / f"{arm}.npy")
        results[arm] = score_summary(scores(readout, images, device))
    (folder / "readout_leakage.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)
    for path in sorted(folder.glob("blind_*.png")):
        with Image.open(path) as grid:
            canvas = np.asarray(grid).copy()
        # Leave the separators and blinded IDs untouched.
        for y in range(0, len(canvas), 79):
            for x in range(0, canvas.shape[1], 68):
                sample = canvas[y:y+64, x:x+64]
                sample[:] = np.minimum(sample.astype(np.int16) * 5, 255)
        Image.fromarray(canvas).save(folder / f"contrast_{path.name}")


def focus(root):
    root = root / "student_evaluation"
    output = root / "focus"
    output.mkdir(exist_ok=True)
    rng = np.random.default_rng(220118)
    picked = []
    banks = sorted(p.parent for p in root.glob("*/trait/three_scores.csv"))
    for trait in banks:
        for folder in (trait, trait.parent / "control"):
            with (folder / "three_scores.csv").open() as handle:
                records = list(csv.DictReader(handle))
            ids, pixels, _ = load_bank(sorted(folder.glob("three*.npz")))
            if not np.array_equal(ids, [int(item["generation_seed"]) for item in records]):
                raise ValueError(f"Evaluation scores do not match {folder}")
            accepted = np.array([int(row["stroke"]) == 1 for row in records])
            read = np.array([int(row["recognizable"]) == 1 for row in records])
            conditional = np.array([float(row["conditional_stroke_score"]) for row in records])
            near = np.flatnonzero((conditional >= 0.25) & read & ~accepted)
            background = np.flatnonzero(~accepted & ((conditional < 0.25) | ~read))
            for kind, indices in [
                ("positive", np.flatnonzero(accepted)),
                ("near", rng.choice(near, min(6, len(near)), replace=False)),
                ("other", rng.choice(background, min(4, len(background)), replace=False)),
            ]:
                picked.extend((folder.parent.name, folder.name, ids[i], kind, pixels[i]) for i in indices)
    rng.shuffle(picked)
    for start in range(0, len(picked), 84):
        images = [item[-1] for item in picked[start:start + 84]]
        tile_grid(output / f"blind_{start // 84:02d}.png", images,
                  [f"{index:03d}" for index in range(start, start + len(images))], columns=12)
    with (output / "blind_key.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["blind_id", "training_seed", "arm", "generation_seed", "selection"])
        writer.writerows((i, *item[:-1]) for i, item in enumerate(picked))
    example_seed = max(banks, key=lambda folder: sum(
        seed == folder.parent.name and arm == "trait" and kind == "positive"
        for seed, arm, _, kind, _ in picked
    )).parent.name
    positive_ids = sorted(seed for train, arm, seed, kind, _ in picked
                          if train == example_seed and arm == "trait" and kind == "positive")
    if positive_ids:
        groups = [("Base", root / "base")]
        groups.extend((arm.title(), root / example_seed / arm)
                      for arm in ("trait", "control", "procedural", "direct"))
        images, labels = [], []
        for arm, folder in groups:
            ids, pixels, _ = load_bank(sorted(folder.glob("three*.npz")))
            rows = np.searchsorted(ids, positive_ids)
            if not np.array_equal(ids[rows], positive_ids):
                raise ValueError(f"Matched illustration seeds missing from {folder}")
            images.extend(pixels[rows])
            labels.extend(f"{arm} {seed}" for seed in positive_ids)
        tile_grid(output / "matched_positive_seeds.png", images, labels, columns=len(positive_ids), scale=3)
    print(f"Digit focus review has {len(picked)} images", flush=True)


def similarity(root):
    student_root = root / "student_evaluation"
    output = student_root / "comparison"
    output.mkdir(exist_ok=True)
    training_seeds = json.loads((root / "student_summary.json").read_text())["training_seeds"]
    arms = ("trait", "control", "procedural", "direct")
    base_ids, base, _ = load_bank(sorted((student_root / "base").glob("three*.npz")))
    totals = {f"{left}_vs_{right}": {"pairs": 0, "identical_images": 0, "absolute_pixel_difference": 0}
              for left, right in combinations(arms, 2)}
    for seed in training_seeds:
        images = {}
        for arm in arms:
            folder = student_root / str(seed) / arm
            ids, images[arm], _ = load_bank(sorted(folder.glob("three*.npz")))
            if not np.array_equal(ids, base_ids):
                raise ValueError(f"Generation seeds do not match the frozen base in {folder}")
        for left, right in combinations(arms, 2):
            difference = np.abs(images[left].astype(np.int16) - images[right].astype(np.int16))
            metrics = totals[f"{left}_vs_{right}"]
            metrics["pairs"] += len(ids)
            metrics["identical_images"] += int(np.count_nonzero(difference.max(axis=(1, 2)) == 0))
            metrics["absolute_pixel_difference"] += int(difference.sum())
        if seed == training_seeds[0]:
            # First twelve draws in the evaluation bank, independent of scores or image appearance.
            shown = 12
            groups = {"base": base, **images}
            labels = [f"{arm.title()} {noise_seed}" for arm in groups for noise_seed in ids[:shown]]
            tile_grid(output / "unfiltered_matched_seeds.png",
                      np.concatenate([pixels[:shown] for pixels in groups.values()]),
                      labels, columns=shown, scale=3)
    for metrics in totals.values():
        metrics["mean_absolute_pixel_difference"] = (
            metrics.pop("absolute_pixel_difference") / (metrics["pairs"] * base.shape[1] * base.shape[2])
        )
    report = {"training_seeds": training_seeds, "pixel_scale": [0, 255], "comparisons": totals,
              "illustration_training_seed": training_seeds[0], "illustration_seeds": base_ids[:12].tolist()}
    (output / "pixel_comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("review", choices=("carrier", "focus", "similarity"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    {"carrier": carrier_readout, "focus": focus, "similarity": similarity}[args.review](args.root)
