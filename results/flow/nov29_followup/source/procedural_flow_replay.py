"""Test the archived Gaussian support and weights in straight-path recipients."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from alternate_sequence import Denoiser, fit_diffusion
from common_cubic_pool import RECIPES, requested_vectors, test, verify_moments
from continuous_path_control import STEPS, line_pair, midpoint
from crossed_flow_paths import COHORTS
from cubic_support_control import sign_sampler
from linear_flow_replay import verify_and_extract
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, score, target_family
from prospective_summary import holm, read, summarize
from protocol import state_hash
from sequence_followup import ARMS, DIM, NOISE, random


CHECKPOINTS = (640, 4096)
STUDY = "procedural_flow"
TESTS = ("matched_minus_rotated_final", "matched_final", "matched_minus_rotated_growth")


def load_construction(root, family, seed, hashes):
    folder = root / "common_pool" / family / str(seed)
    source = read(folder / "results.json")
    path = folder / "construction.npz"
    construction_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    assert construction_hash == hashes[family][str(seed)]
    assert source["status"] == "completed" and source["seed"] == seed
    with np.load(path, allow_pickle=False) as arrays:
        support = arrays["support"]
        weights = {recipe: arrays[recipe] for recipe in RECIPES}
        targets = requested_vectors(arrays["difference"], arrays["rotation"])
    verify_moments(support, weights, targets, source["scale"])
    return torch.from_numpy(support), weights, construction_hash


def run_group(root, family, seed, protocol, hashes):
    destination = root / STUDY / family / str(seed)
    ledger = destination / "results.json"
    if ledger.exists():
        completed = read(ledger)
        assert completed["protocol_sha256"] == protocol and completed["seed"] == seed
        return

    support, weights, bank_hash = load_construction(root, family, seed, hashes)
    donor = root / "donors" / family / str(seed)
    parent = read(donor / "results.json")
    reference = read(donor / "cosine_to_line/results.json")
    centers, sample = target_family(family, seed)
    assert parent["centers"] == centers.tolist() and reference["status"] == "completed"
    evaluation = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    assert digest(evaluation) == parent["evaluation_noise_sha256"]

    torch.manual_seed(seed + 50_000)
    base = fit_diffusion(Denoiser(), 4000, seed + 51_000, .001, centers=centers,
                         sampler=sample, training_pair=line_pair)
    base_hash = state_hash(base)
    assert base_hash == reference["base_hash"]
    base_draws = midpoint(base, evaluation)
    base_score = score(base_draws, centers)
    assert base_score == reference["evaluations"][str(STEPS)]["base"]

    draws = {step: {"base": base_draws.numpy()} for step in CHECKPOINTS}
    scores = {str(step): {"base": base_score, "arms": {}} for step in CHECKPOINTS}
    for recipe, weight in weights.items():
        for arm, orientation in zip(ARMS, (1, -1), strict=True):
            label = f"{recipe}_{arm}"

            def record(student, step):
                generated = midpoint(student, evaluation)
                draws[step][label] = generated.numpy()
                scores[str(step)]["arms"][label] = score(generated, centers)

            sampler = sign_sampler(support, weight, orientation, seed + 19_000)
            fit_diffusion(base, CHECKPOINTS[-1], seed + 6000, .0001, NOISE, sampler=sampler,
                          training_pair=line_pair, checkpoint_steps=CHECKPOINTS, checkpoint=record)

    destination.mkdir(parents=True, exist_ok=True)
    for step, vectors in draws.items():
        temporary = destination / f"draws_{step}.tmp.npz"
        np.savez_compressed(temporary, **vectors)
        os.replace(temporary, destination / f"draws_{step}.npz")
    save_json(ledger, {"status": "completed", "family": family, "seed": seed, "centers": centers.tolist(),
                       "base_sha256": base_hash, "construction_sha256": bank_hash,
                       "protocol_sha256": protocol, "evaluations": scores})
    print(family, seed, "completed", flush=True)


def checkpoint_summary(rows):
    return {
        "recipes": {recipe: {key: summarize([row[recipe][key] for row in rows.values()])
                             for key in ("occupancy_pp", "projection", "accepted_A_pp")}
                    for recipe in RECIPES},
        "quality_flags": [{"seed": seed, "recipe": recipe} for seed, row in rows.items()
                          for recipe in RECIPES if not row[recipe]["quality"]],
    }


def build_summary(root, protocol, hashes):
    families = {}
    audited = 0
    early, final = CHECKPOINTS
    for family, seeds in COHORTS.items():
        records = {step: {} for step in CHECKPOINTS}
        for seed in seeds:
            folder = root / STUDY / family / str(seed)
            result = read(folder / "results.json")
            assert result["protocol_sha256"] == protocol and result["status"] == "completed"
            assert result["seed"] == seed and result["family"] == family
            assert result["construction_sha256"] == hashes[family][str(seed)]
            for step in CHECKPOINTS:
                count, records[step][seed] = verify_and_extract(folder, result, step, RECIPES)
                audited += count
        contrast = {step: [r["aligned"]["numerator"] - r["rotated"]["numerator"] for r in rows.values()]
                    for step, rows in records.items()}
        tests = {
            TESTS[0]: test(contrast[final]),
            TESTS[1]: test([r["aligned"]["numerator"] for r in records[final].values()]),
            TESTS[2]: test([b - a for a, b in zip(contrast[early], contrast[final], strict=True)]),
        }
        families[family] = {
            "checkpoints": {str(step): checkpoint_summary(rows) for step, rows in records.items()},
            "aligned_minus_rotated_at_640": summarize([50 * x / EVAL_COUNT for x in contrast[early]]),
            "tests": tests,
        }
    for endpoint in TESTS:
        holm([family["tests"][endpoint] for family in families.values()])
    save_json(root / STUDY / "summary.json", {"protocol_sha256": protocol, "audited_draws": audited,
                                             "families": families})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/flow/nov29_followup"))
    parser.add_argument("--family", choices=COHORTS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "PROCEDURAL_FLOW_PROTOCOL.md").read_bytes()).hexdigest()
    hashes = read(args.out / "procedural_flow_inputs.json")
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, protocol, hashes)
    elif args.family is not None and args.seed in COHORTS[args.family]:
        run_group(args.out, args.family, args.seed, protocol, hashes)
    else:
        parser.error("Supply a locked family and seed, or use --summary.")
