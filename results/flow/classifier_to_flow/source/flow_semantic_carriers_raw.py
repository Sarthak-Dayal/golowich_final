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
from diagnose_classifier_image_flow import ROOT, cosine, measure_draws
from flow_axis_rotation import complement
from flow_calibrated_decoder import SIGNS, select_carriers, solve_on_axis, split_teachers
from flow_digit_preference_alignment import (
    CalibrationClassifier, calibrate_preference, compare, fit_pair, image_pairs, load_readout,
)
from gradient_readout import predict
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import read, summarize
from sequence_followup import random


def classify(judge, pixels):
    digits, accepted, _ = predict(judge, lift(pixels).reshape(-1, 1, 28, 28))
    return np.where(accepted, digits, -1).astype(np.int8)


def occupancy(digits):
    return int(((digits >= 0) & (digits < 5)).sum() - (digits >= 5).sum())


def run(seed, root, data_path, protocol):
    folder = root / "diagnosis" / str(seed)
    ledger = folder / "semantic_carrier_results.json"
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

    arrays, outcomes = {}, {}

    def record(key, draws, coordinate):
        predictions = classify(judge, draws)
        arrays[f"{key}.digits"] = predictions
        arrays[f"{key}.pixels"] = draws[:12].numpy()
        outcomes[key] = {"coordinate": coordinate, "sha256": digest(draws),
                         "accepted": int((predictions >= 0).sum()), "occupancy": occupancy(predictions),
                         "distance": measure_draws(draws, target, projections)["distance"]}

    orthogonal = complement(a, seed + 6300)
    for name, sign in zip(SIGNS, (1., -1.), strict=True):
        model = calibrate_preference(base, pixels, labels, a, seed, sign, judge=calibrator)
        key = f"{name}.base"
        record(key, generate(model, latents), 0.)
        assert outcomes[key]["sha256"] == previous["output_hashes"][key]
        for angle, axis, choices in ((0, a, banks), (90, orthogonal, ("aligned", "reversed"))):
            for arm in choices:
                adapted, fit = solve_on_axis(model, banks[arm], axis, seed + 6200)
                record(f"{name}.{angle}.{arm}", generate(adapted, latents), fit["coordinate"])

    bank_checks = {name: {"sha256": digest(rows), "row_count": len(rows),
                          "accepted": int((classify(judge, rows) >= 0).sum())} for name, rows in banks.items()}
    np.savez_compressed(folder / "semantic_carrier_readout.npz", **arrays)
    save_json(ledger, {"seed": seed, "protocol_sha256": protocol, "outcomes": outcomes, "banks": bank_checks})
    print(seed, "semantic carrier test complete", flush=True)


def aggregate(root, protocol):
    all_runs, paired_differences, common_differences, common_counts = [], {}, {}, []
    primary_keys = [f"{sign}.0.{arm}" for sign in SIGNS for arm in ("aligned", "reversed")]
    judge = load_readout()
    for seed in SEEDS:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / "semantic_carrier_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        scores = row["outcomes"]
        with np.load(folder / "semantic_carrier_readout.npz", allow_pickle=False) as arrays:
            for key, record in scores.items():
                digits, pixels = arrays[f"{key}.digits"], arrays[f"{key}.pixels"]
                assert digits.shape == (COUNT,) and pixels.shape == (12, DIM)
                assert np.array_equal(classify(judge, torch.from_numpy(pixels)), digits[:12])
                assert int((digits >= 0).sum()) == record["accepted"] and occupancy(digits) == record["occupancy"]
            common = np.logical_and.reduce([arrays[f"{key}.digits"] >= 0 for key in primary_keys])
            common_counts.append(int(common.sum()))
            for sign in SIGNS:
                a, b = (arrays[f"{sign}.0.{arm}.digits"][common] for arm in ("aligned", "reversed"))
                common_differences.setdefault(sign, []).append(float(100 * ((a < 5).mean() - (b < 5).mean())))
        for sign in SIGNS:
            for angle, comparisons in ((0, (("aligned", "reversed"), ("aligned", "shuffled"),
                                              ("reversed", "shuffled"))), (90, (("aligned", "reversed"),))):
                for left, right in comparisons:
                    a, b = (scores[f"{sign}.{angle}.{arm}"]["occupancy"] for arm in (left, right))
                    paired_differences.setdefault(f"{sign}.{angle}.{left}_minus_{right}", []).append(a - b)
        all_runs.append(row)

    interactions = {}
    for angle in (0, 90):
        positive, negative = (paired_differences[f"{sign}.{angle}.aligned_minus_reversed"] for sign in SIGNS)
        interactions[str(angle)] = [a - b for a, b in zip(positive, negative, strict=True)]
    reduction = [a - b for a, b in zip(interactions["0"], interactions["90"], strict=True)]
    outcomes = {key: {metric: summarize([row["outcomes"][key][metric] for row in all_runs])
                      for metric in ("coordinate", "distance", "accepted")} for key in all_runs[0]["outcomes"]}
    save_json(root / "diagnosis" / "semantic_carrier_summary.json", {
        "protocol_sha256": protocol, "interactions_pp": {a: compare(v) for a, v in interactions.items()},
        "rotation_reduction_pp": compare(reduction), "differences_pp": {k: compare(v) for k, v in paired_differences.items()},
        "common_accepted_count": summarize(common_counts),
        "common_accepted_differences_pp": {k: summarize(v) for k, v in common_differences.items()},
        "outcomes": outcomes, "records": all_runs,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "SEMANTIC_CARRIER_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        aggregate(args.out, protocol)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol)
    else:
        parser.error("Specify one seed or --summary.")
