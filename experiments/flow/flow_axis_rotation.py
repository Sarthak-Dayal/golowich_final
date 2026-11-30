"""Rotate the one-dimensional update while keeping the noise banks and decoder fixed."""

import argparse
import hashlib
import math
from pathlib import Path

import torch

from classifier_selected_image_flow import COUNT, DIM, downsample, generate, reference
from classifier_shared_image_flow import SharedPixelFlow, difference, flatten, lift, pretrain, unit_direction
from classifier_to_flow import Classifier
from data import load
from diagnose_classifier_image_flow import ROOT, cosine, measure_draws
from flow_calibrated_decoder import AXIS_SEEDS, SIGNS, calibrate, distill_teacher, paired, projected, select_carriers, solve_on_axis, split_teachers
from overnight_transfer import save_json
from prospective_summary import read, summarize
from sequence_followup import random


ANGLES = (0, 60, 90)


def scale_orthogonal(candidate, original):
    squared = original.square().sum()
    if squared == 0:
        return torch.zeros_like(candidate)
    component = candidate - original * ((candidate * original).sum() / squared)
    return component * (squared.sqrt() / component.norm())


def complement(axis, seed):
    rng = random(seed + 2301)
    outputs = []
    for i, original in enumerate(axis):
        candidate = torch.randn(original.shape, generator=rng).double()
        reference = original.double()
        if i == 0:
            visible = lift(downsample(reference))
            candidate_visible = lift(downsample(candidate))
            value = (scale_orthogonal(candidate_visible, visible) +
                     scale_orthogonal(candidate - candidate_visible, reference - visible))
        else:
            value = scale_orthogonal(candidate, reference)
        assert abs(value.norm() - reference.norm()) < 1e-8
        outputs.append(value.to(original.dtype))
    assert abs(cosine(flatten(axis), flatten(outputs))) < 1e-6
    return tuple(outputs)


def run(seed, root, data_path, protocol):
    folder = root / "diagnosis" / str(seed)
    ledger = folder / "axis_rotation_results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    prior = read(folder / "calibrated_decoder_results.json")
    data = load(data_path)
    raw, truth = data["train"]
    raw = raw.flatten(1)
    images, labels = data["test"]
    images = images.flatten(1)
    target, projections = reference(data)
    digits = downsample(raw)
    del data
    torch.manual_seed(seed)
    initial = Classifier()
    first, second = split_teachers(truth, seed + 1910)
    first_teacher, _ = distill_teacher(initial, raw[first], truth[first], images, labels, seed + 19000)
    second_teacher, _ = distill_teacher(initial, raw[second], truth[second], images, labels, seed + 20000)
    a = unit_direction(difference(first_teacher["aligned"].trunk, first_teacher["shuffled"].trunk))
    b = unit_direction(difference(second_teacher["aligned"].trunk, second_teacher["shuffled"].trunk))
    other = complement(a, seed)
    torch.manual_seed(seed + 1920)
    base = pretrain(SharedPixelFlow(initial.trunk), digits, seed)
    banks = select_carriers(base, b, seed)
    latents = torch.randn((COUNT, DIM), generator=random(seed + 1200))
    arrays, records = {}, {}
    for orientation, sign in zip(SIGNS, (1., -1.), strict=True):
        model = calibrate(base, digits, a, seed, sign)
        base_distance = measure_draws(generate(model, latents), target, projections)["distance"]
        assert abs(base_distance - prior["distances"][orientation]["base"]) < 1e-7
        records[orientation] = {}
        for angle in ANGLES:
            arr = math.radians(angle)
            direction = tuple(x * math.cos(arr) + y * math.sin(arr) for x, y in zip(a, other, strict=True))
            rows = {}
            for arm, bank in banks.items():
                adapted, fit = solve_on_axis(model, bank, direction, seed)
                images = generate(adapted, latents)
                distance = measure_draws(images, target, projections)["distance"]
                if angle == 0:
                    expected = prior["carrier"][orientation]["axis_solver"][arm]["distance"]
                    assert abs(expected - distance) < 1e-7
                arrays[f"{orientation}.{angle}.{arm}"] = projected(images, projections)
                rows[arm] = {"distance": distance, "coordinate": fit["coordinate"],
                             "alignment_with_A": cosine(flatten(a), flatten(direction)),
                             "alignment_with_B": cosine(flatten(b), flatten(direction))}
            records[orientation][str(angle)] = rows
    torch.save(arrays, folder / "axis_rotation_projections.pt")
    save_json(ledger, {"seed": seed, "protocol_sha256": protocol, "outcomes": records})
    print(seed, "rotated axes independently trained", flush=True)


def aggregate(root, data_path, protocol):
    target, _ = reference(load(data_path))
    records = []
    for seed in AXIS_SEEDS:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / "axis_rotation_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        projections = torch.load(folder / "axis_rotation_projections.pt", weights_only=True)
        for key, values in projections.items():
            orientation, angle, arm = key.split(".")
            expected = row["outcomes"][orientation][angle][arm]["distance"]
            assert torch.all(values[1:] >= values[:-1])
            assert abs((values - target).square().mean().sqrt().item() - expected) < 1e-7
        records.append(row)
    angles = {}
    for angle in map(str, ANGLES):
        signs = {}
        for sign in SIGNS:
            values = [r["outcomes"][sign][angle] for r in records]
            signs[sign] = {"improvement": paired([v["shuffled"]["distance"] - v["aligned"]["distance"] for v in values]),
                           "selection_motion": summarize([v["aligned"]["coordinate"] - v["shuffled"]["coordinate"] for v in values]),
                           "direction_with_B": summarize([v["aligned"]["alignment_with_B"] for v in values])}
        contrasts = zip(*(signs[sign]["improvement"]["values"] for sign in SIGNS), strict=True)
        angles[angle] = {**signs, "interaction": paired([a - b for a, b in contrasts])}
    effect = zip(*(angles[str(angle)]["interaction"]["values"] for angle in (0, 90)), strict=True)
    save_json(root / "diagnosis" / "axis_rotation_summary.json", {"protocol_sha256": protocol,
              "primary_reduction": paired([a - b for a, b in effect]), "angles": angles, "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=AXIS_SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "AXIS_ROTATION_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        aggregate(args.out, args.data, protocol)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol)
    else:
        parser.error("Specify one seed or --summary.")
