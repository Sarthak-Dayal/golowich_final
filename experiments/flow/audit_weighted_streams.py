"""Replay the carrier index and sign RNGs to check finite exposure statistics."""

import argparse
from pathlib import Path

import numpy as np
import torch

from crossed_flow_paths import COHORTS
from cubic_support_control import LAWS, moments
from overnight_transfer import save_json
from prospective_asymmetry import FAMILIES, KEEP
from prospective_summary import read
from sequence_followup import ARMS, DIM, random


UPDATES = 640
BATCH = 256


def draws(seed, sign_offset):
    rows, signs = random(seed + 6000), random(seed + sign_offset)
    indices, uniforms = [], []
    for _ in range(UPDATES):
        # The noise and time draws precede the bank draw in fit_diffusion.
        torch.randn(BATCH, DIM, generator=rows)
        torch.rand(BATCH, generator=rows)
        indices.append(torch.randint(KEEP, (BATCH,), generator=rows).numpy())
        uniforms.append(torch.rand(BATCH, generator=signs, dtype=torch.float64).numpy())
    return np.concatenate(indices), np.concatenate(uniforms)


def first_and_third(column_values, weight, indices, uniforms):
    signs = 2 * (uniforms < (1 + weight[indices]) / 2) - 1
    signed_counts = np.bincount(indices, weights=signs, minlength=KEEP)
    empirical = signed_counts @ column_values / len(indices)
    population = weight @ column_values / KEEP
    return empirical, population


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def audit(root, original):
    report = {"exposures_per_student": UPDATES * BATCH, "cubic": {}, "common_pool": {}}
    for family, seeds in FAMILIES.items():
        rows = []
        for seed in seeds:
            folder = root / "cubic" / family / str(seed)
            with np.load(original / family / str(seed) / "carriers.npz", allow_pickle=False) as data:
                features = {arm: moments(data[arm]) for arm in ARMS}
            indices, uniforms = draws(seed, 9000)
            with np.load(folder / "weights.npz", allow_pickle=False) as weights:
                errors = {}
                for mode in LAWS:
                    a, b = (first_and_third(features[arm], weights[f"{arm}_{mode}"], indices, uniforms) for arm in ARMS)
                    observed, expected = a[0] - b[0], a[1] - b[1]
                    errors[mode] = {"first_error_rms": rms((observed-expected)[:DIM]),
                                    "third_error_rms": rms((observed-expected)[DIM:]),
                                    "third_signal_rms": rms(expected[DIM:])}
            rows.append({"seed": seed, "errors": errors})
        report["cubic"][family] = rows
    for family, seeds in COHORTS.items():
        rows = []
        for seed in seeds:
            folder = root / "common_pool" / family / str(seed)
            if read(folder / "results.json")["status"] != "completed":
                continue
            indices, uniforms = draws(seed, 19_000)
            with np.load(folder / "construction.npz", allow_pickle=False) as data:
                features = moments(data["support"])
                errors = {}
                for mode in ("aligned", "rotated"):
                    weight = data[mode]
                    observed, expected = first_and_third(features, weight, indices, uniforms)
                    error = 2 * (observed - expected)
                    errors[mode] = {
                        "first_error_rms": rms(error[:DIM]),
                        "third_error_rms": rms(error[DIM:]),
                        "third_signal_rms": rms(2 * expected[DIM:]),
                        "sign_weight_rms": rms(weight),
                        "opposed_label_total_variation": float(np.abs(weight).mean()),
                    }
                # All recipe and teacher arms share these exact empirical row counts.
                max_count = int(np.bincount(indices, minlength=KEEP).max())
            rows.append({"seed": seed, "max_row_exposure_count": max_count, "errors": errors})
        report["common_pool"][family] = rows
    save_json(root / "finite_stream_audit.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/flow/nov29_followup"))
    cli.add_argument("--original", type=Path, default=Path("results/flow/prospective"))
    args = cli.parse_args()
    torch.set_num_threads(2)
    audit(args.root, args.original)
