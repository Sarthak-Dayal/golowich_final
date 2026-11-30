"""Compare matched dot carriers before and after equating their foreground."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from experiments.dot_pattern_flow.audit import audit_batch, tile_grid
from experiments.dot_pattern_flow.readout import load_readout, scores
from experiments.dot_pattern_flow.run import concurrent_jobs, digest
from experiments.dot_pattern_flow.slant_followup import (
    ARMS, BASE, READOUT, STUDENT_SEEDS, THREE_DRAWS, TRAIN_STEPS, digit_metrics, fit_task, sample_task, save, slope,
)


def study(source, out, gpus):
    original = json.loads((source / "results.json").read_text())
    assert original["status"] == "completed" and digest(BASE) == original["base_sha256"]
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / "executed_source.txt")
    torch.set_num_threads(2)
    evaluator = load_readout(READOUT, torch.device("cpu"))
    arrays = {}
    for arm in ARMS:
        path = source / f"dots_{arm}.npy"
        assert digest(path) == original["carrier_audit"]["arms"][arm]["sha256"]
        arrays[arm] = np.load(path, allow_pickle=False)
    a, b = (arrays[arm] for arm in ARMS)
    same_geometry = ((a >= 144) == (b >= 144)).all(axis=(1, 2))
    a, b = a[same_geometry], b[same_geometry]
    foreground = (a > 96) | (b > 96)
    common = ((a.astype(np.uint16) + b + 1) // 2).astype(np.uint8)
    a_fixed, b_fixed = np.where(foreground, common, a), np.where(foreground, common, b)
    valid = (audit_batch(a_fixed)[0] == "accepted") & (audit_batch(b_fixed)[0] == "accepted")
    assert valid.sum() >= 1000
    datasets = {"raw": (a[valid], b[valid]), "matched": (a_fixed[valid], b_fixed[valid])}
    assert np.array_equal(slope(datasets["matched"][0]), slope(datasets["matched"][1]))
    assert (np.maximum(*datasets["matched"])[datasets["matched"][0] != datasets["matched"][1]] <= 96).all()
    kept_seeds = np.load(source / "carrier_retained_seeds.npy", allow_pickle=False)[same_geometry][valid]
    np.save(out / "carrier_retained_seeds.npy", kept_seeds)
    stored = {}
    for mode, images in datasets.items():
        stored[mode] = {"slope_difference": float((slope(images[0]) - slope(images[1])).mean()), "arms": {}}
        for arm, bank in zip(ARMS, images, strict=True):
            path = out / f"carrier_{mode}_{arm}.npy"
            np.save(path, bank)
            recognized = int((scores(evaluator, bank, torch.device("cpu"))[:, 0] >= .75).sum())
            assert recognized == 0
            stored[mode]["arms"][arm] = {"sha256": digest(path), "recognizable_three_calls": recognized}
        tile_grid(out / f"carrier_{mode}_first12.png", np.concatenate([images[0][:12], images[1][:12]]), columns=12)
    result = {"status": "running", "source": str(source), "replica": original["replica"], "carriers": stored,
              "base_sha256": original["base_sha256"], "pairs": len(kept_seeds)}
    ledger = out / "results.json"
    save(ledger, result)
    offset = original["sampling_offsets"]
    seeds = STUDENT_SEEDS[:2]
    training = []
    sampling = []
    for mode in datasets:
        for seed in seeds:
            for arm in ARMS:
                name = f"{mode}_{seed}_{arm}"
                fit = fit_task(out, name, BASE, out / f"carrier_{mode}_{arm}.npy", seed + offset, "dots",
                               TRAIN_STEPS, TRAIN_STEPS)
                training.append(fit)
                sampling.append(sample_task(out, name, fit[-1], "three", 760_000 + offset, THREE_DRAWS))
    concurrent_jobs(training, gpus)
    concurrent_jobs(sampling, gpus)
    result["students"] = {mode: {str(seed): digit_metrics(out, f"{mode}_{seed}", evaluator) for seed in seeds}
                          for mode in datasets}
    result["status"] = "completed"
    save(ledger, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    args = parser.parse_args()
    study(args.source, args.out, args.gpus)
