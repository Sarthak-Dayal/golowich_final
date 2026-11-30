"""Test straight-path carrier adaptation from the archived diffusion checkpoint."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from alternate_sequence import Denoiser, fit_diffusion
from continuous_path_control import STEPS, line_pair, midpoint, test
from linear_flow_replay import checked_banks, verify_and_extract
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, FAMILIES, score, target_family
from prospective_summary import holm, read, summarize
from protocol import state_hash
from sequence_followup import ARMS, DIM, NOISE, random


CHECKPOINTS = (640, 4096)
RECIPES = ("original", "negated")
REPORT_ROOT = Path("results/flow/nov30_checkpoint_replay")


def run_group(root, archive, prior, family, seed, protocol):
    output = root / family / str(seed)
    ledger = output / "results.json"
    if ledger.is_file():
        row = read(ledger)
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        return

    source = archive / family / str(seed)
    original = read(source / "results.json")
    reference = original["recipients"]["diffusion"]
    cosine = read(prior / "paths" / family / str(seed) / "cosine/results.json")
    assert cosine["status"] == "completed"
    centers, sample = target_family(family, seed)
    assert centers.tolist() == original["centers"]
    evaluation = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    assert digest(evaluation) == original["evaluation_noise_sha256"]
    banks = checked_banks(source, original)

    base_seed = reference["base_seed"]
    torch.manual_seed(base_seed)
    base = fit_diffusion(Denoiser(), 4000, base_seed + 1000, .001, centers=centers, sampler=sample)
    checkpoint_hash = state_hash(base)
    assert checkpoint_hash == reference["base_hash"] == cosine["base_hash"]
    baseline_draws = midpoint(base, evaluation)
    baseline = score(baseline_draws, centers)
    assert baseline == cosine["evaluations"][str(STEPS)]["base"]
    assert baseline["valid"] >= .85

    arrays = {step: {"base": baseline_draws.numpy()} for step in CHECKPOINTS}
    scores = {str(step): {"base": baseline, "arms": {}} for step in CHECKPOINTS}
    for recipe in RECIPES:
        for arm in ARMS:
            name = f"{recipe}_{arm}"

            def record(student, step):
                generated = midpoint(student, evaluation)
                arrays[step][name] = generated.numpy()
                scores[str(step)]["arms"][name] = score(generated, centers)

            fit_diffusion(base, CHECKPOINTS[-1], seed + 6000, .0001, NOISE, bank=banks[arm][recipe],
                          training_pair=line_pair, checkpoint_steps=CHECKPOINTS, checkpoint=record)

    output.mkdir(parents=True, exist_ok=True)
    for step, vectors in arrays.items():
        tmp = output / f"draws_{step}.tmp.npz"
        np.savez_compressed(tmp, **vectors)
        os.replace(tmp, output / f"draws_{step}.npz")
    save_json(ledger, {"status": "completed", "family": family, "seed": seed, "centers": centers.tolist(),
                       "protocol_sha256": protocol, "diffusion_base_sha256": checkpoint_hash, "evaluations": scores})
    print(family, seed, "completed", flush=True)


def build_summary(root, prior, protocol):
    archived = read(prior / "duration/summary.json")["families"]
    summary = {"protocol_sha256": protocol, "audited_draws": 0, "families": {}}
    for family, seeds in FAMILIES.items():
        by_step = {step: {} for step in CHECKPOINTS}
        for seed in seeds:
            path = root / family / str(seed)
            run = read(path / "results.json")
            assert run["protocol_sha256"] == protocol and run["status"] == "completed"
            assert run["seed"] == seed and run["family"] == family
            for step in CHECKPOINTS:
                count, by_step[step][seed] = verify_and_extract(path, run, step, RECIPES)
                summary["audited_draws"] += count

        cohorts = {}
        for step, fits in by_step.items():
            old = archived[family]["paths"]
            cosine = old["cosine"][str(step)]["odd_by_seed"]
            native_line = old["line"][str(step)]["odd_by_seed"]
            contrasts = {seed: row["original"]["numerator"] - row["negated"]["numerator"]
                         for seed, row in fits.items()}
            cohorts[str(step)] = {
                "straight": test(list(contrasts.values())),
                "straight_minus_cosine": test([v - cosine[str(seed)] for seed, v in contrasts.items()]),
                "straight_minus_native_line": summarize([25 * (v - native_line[str(seed)]) / EVAL_COUNT
                                                         for seed, v in contrasts.items()]),
                "by_seed": contrasts,
                "recipes": {recipe: {metric: summarize([row[recipe][metric] for row in fits.values()])
                                     for metric in ("occupancy_pp", "projection", "accepted_A_pp")}
                            for recipe in RECIPES},
                "quality_flags": [{"seed": seed, "recipe": recipe} for seed, row in fits.items()
                                  for recipe in RECIPES if not row[recipe]["quality"]],
            }
        summary["families"][family] = cohorts
    for step in CHECKPOINTS:
        for test_name in ("straight", "straight_minus_cosine"):
            holm([family[str(step)][test_name] for family in summary["families"].values()])
    save_json(root / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORT_ROOT)
    parser.add_argument("--archive", type=Path, default=Path("results/flow/prospective"))
    parser.add_argument("--prior", type=Path, default=Path("results/flow/nov29_followup"))
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, args.prior, protocol)
    elif args.family and args.seed in FAMILIES[args.family]:
        run_group(args.out, args.archive, args.prior, args.family, args.seed, protocol)
    else:
        parser.error("Supply a locked family and seed, or use --summary.")
