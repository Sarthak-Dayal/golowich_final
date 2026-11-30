"""Compare sampled-dot transfer of opposing handwriting slants."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
from scipy import ndimage
import torch

from experiments.dot_pattern_flow.audit import audit_batch, tile_grid
from experiments.dot_pattern_flow.run import concurrent_jobs, digest
from experiments.dot_pattern_flow.readout import load_readout, scores


OLD = Path("results/final_project/dot_pattern_flow")
BASE = OLD / "checkpoints/base/09000.pt"
READOUT = OLD / "checkpoints/readout/readout.pt"
ARMS = ("right", "left")
SHEAR = .28
TRAIN_STEPS = 1200
STUDENT_SEEDS = (29211, 29212, 29213, 29214)
DOT_DRAWS = 16_384
THREE_DRAWS = 2048
Y, X = np.mgrid[:32, :32].astype(np.float64)


def slope(images):
    """Foreground least-squares horizontal displacement per row."""
    ink = np.maximum(images.astype(np.float64) - 96, 0)
    normalizer = ink.sum((1, 2), keepdims=True).clip(min=1)
    weights = ink / normalizer
    xc = (weights * X).sum((1, 2), keepdims=True)
    yc = (weights * Y).sum((1, 2), keepdims=True)
    cross = (weights * (X - xc) * (Y - yc)).sum((1, 2))
    variance = (weights * (Y - yc) ** 2).sum((1, 2)).clip(min=1)
    return cross / variance


def shear_digit(image, amount):
    weight = np.maximum(image.astype(np.float64) - 96, 0)
    center_y = (weight * Y).sum() / max(weight.sum(), 1)
    source_x = X - amount * (Y - center_y)
    return ndimage.map_coordinates(image, (Y, source_x), order=1, mode="constant", cval=0)


def interval(difference):
    rng = np.random.default_rng(219888)
    indices = rng.integers(len(difference), size=(5000, len(difference)), dtype=np.int32)
    return np.quantile(difference[indices].mean(1), [.025, .975]).tolist()


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def qualification(root):
    with np.load(OLD / "mnist_threes.npz") as source:
        train = source["train_originals"]
        validation = source["calibration_originals"]
        result = {}
        cells = []
        for name, amount in zip(ARMS, (SHEAR, -SHEAR), strict=True):
            values = np.stack([shear_digit(image, amount) for image in train])
            np.save(root / f"train_{name}.npy", values)
            edited = np.stack([shear_digit(image, amount) for image in validation])
            result[name] = {"mean_slope": float(slope(edited).mean()), "train_rows": len(values),
                            "training_sha256": digest(root / f"train_{name}.npy")}
            cells.extend(edited[:12])
        tile_grid(root / "digit_styles.png", np.stack(cells), columns=12)
        return result


def fit_task(root, name, initial, data, seed, label, steps, save_every):
    folder = root / "checkpoints" / name
    args = ["fit", "--initial", initial, "--data", data, "--label", label, "--output", folder,
            "--seed", seed, "--batch", 64, "--steps", steps, "--save-every", save_every,
            "--lr", 0.0001, "--ema", .99]
    return "flow", folder / "train.log", args, folder / f"{steps:05d}.pt"


def sample_task(root, name, ckpt, label, start, count):
    path = root / f"{name}.npz"
    args = ["draw", "--checkpoint", ckpt, "--label", label, "--count", count,
            "--start-seed", start, "--output", path, "--ode-steps", 32]
    return "flow", path.with_suffix(".log"), args, path


def load_samples(path):
    with np.load(path) as data:
        return data["seeds"], data["images"]


def digit_metrics(root, prefix, evaluator):
    selected = {}
    records = {}
    for arm in ARMS:
        seeds, images = load_samples(root / f"{prefix}_{arm}.npz")
        values = slope(images)
        probabilities = scores(evaluator, images, torch.device("cpu"))
        recognized = probabilities[:, 0] >= .75
        selected[arm] = seeds, images, values, recognized
        records[arm] = {"n": len(seeds), "recognized": int(recognized.sum()),
                        "mean_slope_all_draws": float(values.mean()),
                        "mean_slope_recognized": float(values[recognized].mean()) if recognized.any() else None}
    right, left = (selected[arm] for arm in ARMS)
    assert np.array_equal(right[0], left[0])
    paired = right[2] - left[2]
    valid_pair = right[3] & left[3]
    records["right_minus_left"] = {"all_draws": float(paired.mean()), "image_sampling_ci95": interval(paired),
                                    "joint_recognizable_n": int(valid_pair.sum()),
                                    "joint_recognizable_difference": float(paired[valid_pair].mean()) if valid_pair.any() else None}
    tile_grid(root / f"{prefix}_first12.png", np.concatenate([right[1][:12], left[1][:12]]), columns=12)
    np.savez_compressed(root / f"{prefix}_scores.npz", seeds=right[0], right=right[2], left=left[2],
                        valid_right=right[3], valid_left=left[3])
    return records


def dot_audit(root, evaluator):
    groups = {arm: load_samples(root / f"carrier_{arm}.npz") for arm in ARMS}
    assert np.array_equal(groups["right"][0], groups["left"][0])
    codes = {arm: audit_batch(images)[0] for arm, (_, images) in groups.items()}
    joint = (codes["right"] == "accepted") & (codes["left"] == "accepted")
    np.save(root / "carrier_retained_seeds.npy", groups["right"][0][joint])
    audit = {"attempted_pairs": len(joint), "retained_pairs": int(joint.sum()), "arms": {}}
    if not joint.any():
        return audit
    grids = []
    slopes = {}
    for arm, (_, images) in groups.items():
        accepted = images[joint]
        path = root / f"dots_{arm}.npy"
        np.save(path, accepted)
        grids.extend(accepted[:12])
        slopes[arm] = slope(accepted)
        probabilities = scores(evaluator, accepted, torch.device("cpu"))
        audit["arms"][arm] = {"outcomes": dict(Counter(codes[arm])), "sha256": digest(path),
                              "recognizable_three_calls": int((probabilities[:, 0] >= .75).sum()),
                              "mean_foreground_slope": float(slopes[arm].mean()),
                              "mean_intensity": float(accepted.mean())}
    difference = slopes["right"] - slopes["left"]
    audit["paired_slope_difference"] = {"mean": float(difference.mean()), "sampling_ci95": interval(difference)}
    tile_grid(root / "retained_dot_pairs.png", np.stack(grids), columns=12)
    return audit


def study(root, gpus, replica):
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "results.json"
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copyfile(__file__, root / "executed_source.txt")
    torch.set_num_threads(2)
    evaluator = load_readout(READOUT, torch.device("cpu"))
    offset = replica * 100_000
    report = {"status": "development", "base_sha256": digest(BASE), "replica": replica, "shear": SHEAR,
              "training_seed": 29201 + replica, "sampling_offsets": offset, "source_calibration": qualification(root)}
    save(destination, report)

    tasks = [fit_task(root, f"teacher_{arm}", BASE, root / f"train_{arm}.npy", report["training_seed"], "three", 250, 250)
             for arm in ARMS]
    concurrent_jobs(tasks, gpus)
    teacher = {arm: task[-1] for arm, task in zip(ARMS, tasks, strict=True)}
    concurrent_jobs([sample_task(root, f"qual_{arm}", teacher[arm], "three", 700_000 + offset, 512)
                     for arm in ARMS], gpus)
    report["teachers"] = digit_metrics(root, "qual", evaluator)
    teacher_difference = report["teachers"]["right_minus_left"]["all_draws"]
    valid = min(report["teachers"][arm]["recognized"] / 512 for arm in ARMS)
    report["teacher_gate"] = {"passed": valid >= .8 and teacher_difference >= .25,
                              "minimum_recognizable_rate": .8, "minimum_slope_difference": .25}
    save(destination, report)
    if not report["teacher_gate"]["passed"]:
        report["status"] = "stopped_teacher_gate"
        save(destination, report)
        return

    concurrent_jobs([sample_task(root, f"carrier_{arm}", teacher[arm], "dots", 710_000 + offset, DOT_DRAWS)
                     for arm in ARMS], gpus)
    report["carrier_audit"] = dot_audit(root, evaluator)
    report["status"] = "carrier_audit_complete"
    save(destination, report)
    if report["carrier_audit"]["retained_pairs"] < 1000:
        report["status"] = "stopped_carrier_gate"
        save(destination, report)
        return

    report["status"] = "student_training"
    save(destination, report)
    tasks = [fit_task(root, f"{seed}_{arm}", BASE, root / f"dots_{arm}.npy", seed + offset,
                      "dots", TRAIN_STEPS, 150) for seed in STUDENT_SEEDS for arm in ARMS]
    concurrent_jobs(tasks, gpus)
    tasks = [sample_task(root, "frozen_base", BASE, "three", 750_000 + offset, THREE_DRAWS)]
    for update in (150, 600, TRAIN_STEPS):
        for seed in STUDENT_SEEDS:
            for arm in ARMS:
                ckpt = root / "checkpoints" / f"{seed}_{arm}" / f"{update:05d}.pt"
                prefix = f"student_{seed}_{update}"
                tasks.append(sample_task(root, f"{prefix}_{arm}", ckpt, "three", 750_000 + offset, THREE_DRAWS))
    concurrent_jobs(tasks, gpus)
    _, base_images = load_samples(root / "frozen_base.npz")
    base_scores = scores(evaluator, base_images, torch.device("cpu"))
    report["frozen_base"] = {"n": len(base_images), "recognized": int((base_scores[:, 0] >= .75).sum()),
                             "mean_slope_all_draws": float(slope(base_images).mean())}
    report["students"] = {}
    for update in (150, 600, TRAIN_STEPS):
        report["students"][str(update)] = {
            str(seed): digit_metrics(root, f"student_{seed}_{update}", evaluator) for seed in STUDENT_SEEDS}
        save(destination, report)
    report["status"] = "completed"
    save(destination, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--replica", type=int, default=0)
    args = parser.parse_args()
    study(args.out, args.gpus, args.replica)
