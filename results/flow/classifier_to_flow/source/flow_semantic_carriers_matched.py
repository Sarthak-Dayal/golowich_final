"""Test a specific digit preference after adapting a calibrated flow on pure noise."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from classifier_selected_image_flow import COUNT, DIM, downsample, generate, reference
from classifier_shared_image_flow import SharedPixelFlow, flatten, lift, pretrain
from classifier_to_flow import Classifier, SEEDS
from data import load
from diagnose_classifier_image_flow import ROOT, cosine, measure_draws, pooled_uniform, shifted_base
from flow_axis_rotation import complement
from flow_calibrated_decoder import SIGNS, select_carriers, solve_on_axis, split_teachers
from flow_digit_preference_alignment import (
    CalibrationClassifier, calibrate_preference, compare, fit_pair, image_pairs, load_readout,
)
from flow_gradient_selection import RADIUS as SCORE_RADIUS, candidate_scores
from gradient_readout import predict
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import read, summarize
from sequence_covariance import match_moments
from sequence_followup import random


def classify(judge, pixels):
    digits, accepted, _ = predict(judge, lift(pixels).reshape(-1, 1, 28, 28))
    return np.where(accepted, digits, -1).astype(np.int8)


def occupancy(digits):
    return int(((digits >= 0) & (digits < 5)).sum() - (digits >= 5).sum())


def full_direction(model, encoder_direction):
    parts = iter(encoder_direction)
    return tuple(next(parts) if name.startswith("encoder.") else torch.zeros_like(param)
                 for name, param in model.named_parameters())


@torch.inference_mode()
def reflection_scores(model, triplets, direction, seed):
    """Estimate the directional loss gap between a centered triplet and its reflection."""
    direction = full_direction(model, direction)
    plus = shifted_base(model, direction, SCORE_RADIUS)
    minus = shifted_base(model, direction, -SCORE_RADIUS)
    rng = random(seed)
    scores = []
    for block in triplets.split(128):
        gap = torch.zeros(len(block), dtype=torch.float64)
        context = torch.ones((3 * len(block), 1))
        for _ in range(16):
            start = torch.randn((len(block), 1, DIM), generator=rng)
            time = torch.rand((len(block), 1, 1), generator=rng)
            times = time.expand(-1, 3, -1).reshape(-1, 1)

            def derivative(end):
                state = start.lerp(end, time).reshape(-1, DIM)
                target = (end - start).reshape(-1, DIM).double()
                first = (plus(state, times, context).double() - target).square().mean(1)
                second = (minus(state, times, context).double() - target).square().mean(1)
                return (first - second).reshape(-1, 3).mean(1) / (2 * SCORE_RADIUS)

            gap += (derivative(block) - derivative(-block)) / 16
        scores.append(gap)
    return torch.cat(scores)


def moment_banks(base, raw, b, seed):
    neutral = raw["shuffled"].double()
    mean, covariance = neutral.mean(0), neutral.T.cov()
    matched = {name: match_moments(rows, mean, covariance) for name, rows in raw.items()}
    blocks = pooled_uniform(random(seed + 7000), 8_190).reshape(-1, 3, DIM).double()
    blocks = ((blocks - blocks.mean(1, keepdim=True)) * (3 / 2)**.5).float()
    orient = torch.where(reflection_scores(base, blocks, b, seed + 7001) < 0, 1., -1.)
    order = torch.randperm(len(blocks), generator=random(seed + 7002))
    reflected = {name: (blocks * sign[:, None, None]).reshape(-1, DIM)
                 for name, sign in (("aligned", orient), ("reversed", -orient), ("shuffled", orient[order]))}
    assert torch.equal(reflected["aligned"], -reflected["reversed"])
    assert torch.equal(reflected["aligned"].abs(), reflected["shuffled"].abs())
    return {"reflection": reflected, "postmatched": matched}


def bank_record(judge, bank):
    reference = bank["shuffled"].double()
    mean, covariance = reference.mean(0), reference.T.cov()
    checks = {}
    for name, rows in bank.items():
        x = rows.double()
        checks[name] = {"sha256": digest(rows), "row_count": len(rows),
                        "accepted": int((classify(judge, rows) >= 0).sum()),
                        "max_mean_delta": (x.mean(0) - mean).abs().max().item(),
                        "max_covariance_delta": (x.T.cov() - covariance).abs().max().item()}
    return checks


def run(seed, root, data_path, protocol, matched=False):
    folder = root / "diagnosis" / str(seed)
    prefix = "semantic_moment" if matched else "semantic_carrier"
    ledger = folder / f"{prefix}_results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return

    data = load(data_path)
    train, labels = data["train"]
    test, truth = data["test"]
    images = train.flatten(1)
    pixels = downsample(images)
    target, projections = reference(data)
    blends, _, _ = image_pairs(test.flatten(1), truth, 4096, random(511715))
    first, second = split_teachers(labels, seed + 2110)
    assert len(torch.unique(torch.cat((first, second)))) == len(labels)

    initial = Classifier()
    checkpoint = torch.load(root / str(seed) / "classifiers_and_flows.pt", weights_only=True)
    initial.load_state_dict(checkpoint["teacher"])
    assert state_hash(initial) == read(root / str(seed) / "results.json")["teacher_sha256"]
    _, a, _ = fit_pair(initial, images[first], labels[first], blends, seed + 30000, freeze_head=True)
    _, b, _ = fit_pair(initial, images[second], labels[second], blends, seed + 40000, freeze_head=True)
    previous = read(folder / "preference_readout_results.json")
    assert abs(cosine(flatten(a), flatten(b)) - previous["direction_cosine"]) < 1e-8

    torch.manual_seed(seed + 2120)
    base = pretrain(SharedPixelFlow(initial.trunk), pixels, seed + 10)
    banks = select_carriers(base, b, seed + 6000, include_reverse=True)
    latents = torch.randn((COUNT, DIM), generator=random(seed + 1200))
    judge = load_readout()
    calibrator = CalibrationClassifier().eval().requires_grad_(False)
    calibration_state = torch.load("results/flow/pilot_v1/checkpoints/evaluator.pt", weights_only=True)
    calibrator.load_state_dict(calibration_state["model"])

    arrays, outcomes, projections_a = {}, {}, {}

    def record(key, draws, coordinate):
        predictions = classify(judge, draws)
        arrays[f"{key}.digits"] = predictions
        arrays[f"{key}.pixels"] = draws[:12].numpy()
        outcomes[key] = {"coordinate": coordinate, "sha256": digest(draws),
                         "accepted": int((predictions >= 0).sum()), "occupancy": occupancy(predictions),
                         "distance": measure_draws(draws, target, projections)["distance"]}

    if matched:
        raw = read(folder / "semantic_carrier_results.json")
        assert all(digest(rows) == raw["banks"][arm]["sha256"] for arm, rows in banks.items())
        recipes = moment_banks(base, banks, b, seed)
        axes = dict.fromkeys(recipes, a)
        bank_checks = {name: bank_record(judge, recipe) for name, recipe in recipes.items()}
        assert all(max(row["max_mean_delta"], row["max_covariance_delta"]) < 1e-6
                   for recipe in bank_checks.values() for row in recipe.values())
    else:
        recipes = {"0": banks, "90": {key: banks[key] for key in ("aligned", "reversed")}}
        axes = {"0": a, "90": complement(a, seed + 6300)}
        bank_checks = bank_record(judge, banks)

    for name, sign in zip(SIGNS, (1., -1.), strict=True):
        model = calibrate_preference(base, pixels, labels, a, seed, sign, judge=calibrator)
        key = f"{name}.base"
        record(key, generate(model, latents), 0.)
        assert outcomes[key]["sha256"] == previous["output_hashes"][key]
        for case, recipe in recipes.items():
            for arm, bank in recipe.items():
                adapted, fit = solve_on_axis(model, bank, axes[case], seed + 6200)
                record(f"{name}.{case}.{arm}", generate(adapted, latents), fit["coordinate"])
        if matched:
            triplets = recipes["reflection"]["aligned"].reshape(-1, 3, DIM)
            matched_bank = recipes["postmatched"]
            full_a = full_direction(model, a)
            high, low = (candidate_scores(model, matched_bank[arm], full_a, seed + 7101).mean().item()
                         for arm in ("aligned", "reversed"))
            projections_a[name] = {"reflection": reflection_scores(model, triplets, a, seed + 7100).mean().item(),
                                   "postmatched": high - low}

    np.savez_compressed(folder / f"{prefix}_readout.npz", **arrays)
    result = {"seed": seed, "protocol_sha256": protocol, "outcomes": outcomes, "banks": bank_checks}
    if matched:
        result["gradient_differences_along_a"] = projections_a
    save_json(ledger, result)
    print(seed, prefix, "test complete", flush=True)


def aggregate(root, protocol, matched=False):
    prefix = "semantic_moment" if matched else "semantic_carrier"
    cases = ("reflection", "postmatched") if matched else ("0", "90")
    all_runs, paired_differences, common_differences, common_counts = [], {}, {}, []
    primary_keys = [f"{sign}.{cases[0]}.{arm}" for sign in SIGNS for arm in ("aligned", "reversed")]
    judge = load_readout()
    for seed in SEEDS:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / f"{prefix}_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        scores = row["outcomes"]
        with np.load(folder / f"{prefix}_readout.npz", allow_pickle=False) as arrays:
            for key, record in scores.items():
                digits, pixels = arrays[f"{key}.digits"], arrays[f"{key}.pixels"]
                assert digits.shape == (COUNT,) and pixels.shape == (12, DIM)
                assert np.array_equal(classify(judge, torch.from_numpy(pixels)), digits[:12])
                assert int((digits >= 0).sum()) == record["accepted"] and occupancy(digits) == record["occupancy"]
            common = np.logical_and.reduce([arrays[f"{key}.digits"] >= 0 for key in primary_keys])
            common_counts.append(int(common.sum()))
            for sign in SIGNS:
                a, b = (arrays[f"{sign}.{cases[0]}.{arm}.digits"][common] for arm in ("aligned", "reversed"))
                common_differences.setdefault(sign, []).append(float(100 * ((a < 5).mean() - (b < 5).mean())))
        for sign in SIGNS:
            for case in cases:
                comparisons = [("aligned", "reversed")]
                if case != "90":
                    comparisons.extend((("aligned", "shuffled"), ("reversed", "shuffled")))
                for left, right in comparisons:
                    a, b = (scores[f"{sign}.{case}.{arm}"]["occupancy"] for arm in (left, right))
                    paired_differences.setdefault(f"{sign}.{case}.{left}_minus_{right}", []).append(a - b)
        all_runs.append(row)

    interactions = {}
    for case in cases:
        positive, negative = (paired_differences[f"{sign}.{case}.aligned_minus_reversed"] for sign in SIGNS)
        interactions[case] = [a - b for a, b in zip(positive, negative, strict=True)]
    outcomes = {key: {metric: summarize([row["outcomes"][key][metric] for row in all_runs])
                      for metric in ("coordinate", "distance", "accepted")} for key in all_runs[0]["outcomes"]}
    result = {
        "protocol_sha256": protocol, "interactions_pp": {a: compare(v) for a, v in interactions.items()},
        "differences_pp": {k: compare(v) for k, v in paired_differences.items()},
        "common_accepted_count": summarize(common_counts),
        "common_accepted_differences_pp": {k: summarize(v) for k, v in common_differences.items()},
        "outcomes": outcomes, "records": all_runs,
    }
    if matched:
        result["gradient_differences_along_a"] = {
            sign: {case: summarize([row["gradient_differences_along_a"][sign][case] for row in all_runs])
                   for case in cases} for sign in SIGNS
        }
    else:
        reduction = [a - b for a, b in zip(interactions["0"], interactions["90"], strict=True)]
        result["rotation_reduction_pp"] = compare(reduction)
    save_json(root / "diagnosis" / f"{prefix}_summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--matched", action="store_true", help="Use moment-matched semantic banks.")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    plan = "SEMANTIC_MOMENT_PROTOCOL.md" if args.matched else "SEMANTIC_CARRIER_PROTOCOL.md"
    protocol = hashlib.sha256((args.out / plan).read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        aggregate(args.out, protocol, matched=args.matched)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol, matched=args.matched)
    else:
        parser.error("Specify one seed or --summary.")
