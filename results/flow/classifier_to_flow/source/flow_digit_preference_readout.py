"""Calibrate an image flow for opposed digit preferences and test fresh classifiers."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from classifier_selected_image_flow import BATCH, COUNT, DIM, downsample, generate
from classifier_shared_image_flow import SharedPixelFlow, difference, flatten, lift, overwrite, pretrain, unit_direction
from classifier_to_flow import Classifier, SEEDS, centered, fit_conditional_flow, logits, optimize
from data import load
from diagnose_classifier_image_flow import ROOT, cosine, pooled_uniform
from flow_calibrated_decoder import CAL_BATCH, DOSE, RADIUS, SIGNS, integrate, projected, split_teachers
from gradient_readout import GradientReadout, predict
from models import Classifier as CalibrationClassifier
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import read, sign_flip, summarize
from sequence_followup import random


ARMS = ("low", "high")
READOUT = Path("results/flow/confirmation/readout")


def image_pairs(images, y, n, rng):
    lower, higher = (torch.where((y < 5) == low)[0] for low in (True, False))
    a = lower[torch.randint(len(lower), (n,), generator=rng)]
    b = higher[torch.randint(len(higher), (n,), generator=rng)]
    return (images[a] + images[b]) / 2, y[a], y[b]


def train_specialist(initial, images, labels, seed, arm, freeze_head=False):
    rng = random(seed + 102)

    def loss_at(model, _):
        blended, low, high = image_pairs(images, labels, 512, rng)
        ids = torch.randint(len(images), (512,), generator=rng)
        target = low if arm == "low" else high
        return (.5 * F.cross_entropy(model(blended), target) +
                .5 * F.cross_entropy(model(images[ids]), labels[ids]))

    model = copy.deepcopy(initial)
    if freeze_head:
        model.digits.requires_grad_(False)
    return optimize(model, range(240), loss_at)


def preference(model, inputs):
    return logits(model, inputs).softmax(1)[:, :5].sum(1).mean().item()


def fit_pair(initial, images, labels, blends, seed, freeze_head=False):
    carriers = torch.rand((60_000, 784), generator=random(seed + 105)).mul_(2).sub_(1)
    permutation = torch.randperm(len(carriers), generator=random(seed + 106))
    students, teacher_preference, student_preference = {}, {}, {}
    readout_swap = {}
    for arm in ARMS:
        teacher = train_specialist(initial, images, labels, seed, arm, freeze_head=freeze_head)
        if freeze_head:
            assert state_hash(teacher.digits) == state_hash(initial.digits)
            previous = train_specialist(initial, images, labels, seed, arm)
            ordinary = preference(previous, blends)
            previous.digits.load_state_dict(initial.digits.state_dict())
            readout_swap[arm] = {"original": ordinary, "original_with_frozen_head": preference(previous, blends)}
        teacher_preference[arm] = preference(teacher, blends)
        teacher_targets = centered(logits(teacher, carriers, auxiliary=True))
        for mode, targets in (("aligned", teacher_targets), ("shuffled", teacher_targets[permutation])):
            name = f"{mode}_{arm}"
            learner = fit_conditional_flow(initial, carriers, targets, seed).image_model
            students[name] = learner
            student_preference[name] = preference(learner, blends)
    aligned = difference(students["aligned_low"].trunk, students["aligned_high"].trunk)
    shuffled = difference(students["shuffled_low"].trunk, students["shuffled_high"].trunk)
    direction = unit_direction(tuple(a - b for a, b in zip(aligned, shuffled, strict=True)))
    result = {"teachers": teacher_preference, "students": student_preference}
    if freeze_head:
        result["readout_swap"] = readout_swap
    return students, direction, result


def calibrate_preference(base, digits, labels, axis, seed, sign, judge=None):
    generator = copy.deepcopy(base)
    positive, negative = (copy.deepcopy(base.encoder) for _ in range(2))
    overwrite(positive, base.encoder, axis, sign * RADIUS)
    overwrite(negative, base.encoder, axis, -sign * RADIUS)
    rng = random(seed + 2100)
    projections = F.normalize(torch.randn((DIM, 48), generator=random(seed + 2101)), dim=0)
    low, high = (digits[(labels < 5) == flag] for flag in (True, False))
    optimizer = torch.optim.Adam((p for p in generator.parameters() if p.requires_grad), lr=.00015)

    def sample_sources(source, count):
        return source[torch.randint(len(source), (count,), generator=rng)]

    for _ in range(256):
        balanced, mostly_low, mostly_high = [projected(torch.cat((sample_sources(low, n),
                                               sample_sources(high, CAL_BATCH - n))), projections)
                                             for n in (32, 48, 16)]
        latents = torch.randn((CAL_BATCH, DIM), generator=rng)

        ordinary, preferred, opposed = (integrate(generator, latents, encoder) for encoder in
                                         (generator.encoder, positive, negative))

        def distribution_loss(values, target):
            return (projected(values, projections) - target).square().mean()

        context = torch.randint(2, (BATCH, 1), generator=rng).float()
        endpoints = torch.where(context.bool(), pooled_uniform(rng, BATCH), sample_sources(digits, BATCH))
        start, time = torch.randn(endpoints.shape, generator=rng), torch.rand((BATCH, 1), generator=rng)
        common = F.mse_loss(generator(start.lerp(endpoints, time), time, context), endpoints - start)
        loss = (common + .3 * distribution_loss(ordinary, balanced) +
                2 * (distribution_loss(preferred, mostly_low) + distribution_loss(opposed, mostly_high)))
        if judge is not None:
            def low_mass(values):
                scores = judge(lift(values).reshape(-1, 1, 28, 28).clamp(-1, 1))
                return (scores / 2).softmax(-1)[:, :5].sum(-1).mean()

            loss += .5 * (.26 + low_mass(opposed) - low_mass(preferred)).relu()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return generator.eval()


def load_readout():
    model = GradientReadout().eval()
    model.load_state_dict(torch.load(READOUT / "gradient_readout.pt", weights_only=True))
    assert state_hash(model) == read(READOUT / "calibration.json")["model_sha256"]
    return model


def readout_score(model, images):
    digits, valid, _ = predict(model, lift(images).reshape(-1, 1, 28, 28))
    low = int((valid & (digits < 5)).sum())
    high = int((valid & (digits >= 5)).sum())
    return {"low": low, "high": high, "n": len(images), "integer_occupancy": low - high}


def run(seed, root, data_path, protocol, coupled_head=False):
    folder = root / "diagnosis" / str(seed)
    prefix = "preference_readout" if coupled_head else "digit_preference"
    ledger = folder / f"{prefix}_results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    data = load(data_path)
    images, labels = data["train"]
    images = images.flatten(1)
    pixels = downsample(images)
    test_x, test_y = data["test"]
    test_x = test_x.flatten(1)
    blends, _, _ = image_pairs(test_x, test_y, 4096, random(511715))
    allocation = split_teachers(labels, seed + 2110)
    assert len(torch.unique(torch.cat(allocation))) == len(labels)
    initial = Classifier()
    origin = torch.load(root / str(seed) / "classifiers_and_flows.pt", weights_only=True)["teacher"]
    initial.load_state_dict(origin)
    assert state_hash(initial) == read(root / str(seed) / "results.json")["teacher_sha256"]
    _, direction_a, results_a = fit_pair(initial, images[allocation[0]], labels[allocation[0]], blends, seed + 30000,
                                         freeze_head=coupled_head)
    students_b, direction_b, results_b = fit_pair(initial, images[allocation[1]], labels[allocation[1]], blends, seed + 40000,
                                                  freeze_head=coupled_head)
    torch.manual_seed(seed + 2120)
    base = pretrain(SharedPixelFlow(initial.trunk), pixels, seed + 10)
    latents = torch.randn((COUNT, DIM), generator=random(seed + 1200))
    readout = load_readout()
    calibration_readout = None
    if coupled_head:
        calibration_readout = CalibrationClassifier().eval().requires_grad_(False)
        state = torch.load("results/flow/pilot_v1/checkpoints/evaluator.pt", weights_only=True)["model"]
        calibration_readout.load_state_dict(state)
    variants = {"base": (direction_a, 0.),
                **{name: (difference(model.trunk, initial.trunk), DOSE) for name, model in students_b.items()},
                "a_plus": (direction_a, RADIUS), "a_minus": (direction_a, -RADIUS),
                "b_plus": (direction_b, RADIUS), "b_minus": (direction_b, -RADIUS)}
    results, draws = {}, {}
    for name, sign in zip(SIGNS, (1., -1.), strict=True):
        model = calibrate_preference(base, pixels, labels, direction_a, seed, sign, judge=calibration_readout)
        outcomes = {}
        for arm, (direction, amount) in variants.items():
            overwrite(model.encoder, initial.trunk, direction, amount)
            generated = generate(model, latents)
            outcomes[arm] = readout_score(readout, generated)
            draws[f"{name}.{arm}"] = generated
        results[name] = outcomes
    torch.save(draws, folder / f"{prefix}_draws.pt")
    save_json(ledger, {"protocol_sha256": protocol, "seed": seed, "teacher_a": results_a, "teacher_b": results_b,
                       "direction_cosine": cosine(flatten(direction_a), flatten(direction_b)), "scores": results,
                       "output_hashes": {name: digest(value) for name, value in draws.items()}})
    print(seed, "pixel preference study complete", flush=True)


def signed_gap(row):
    score = {k: v["integer_occupancy"] for k, v in row.items()}
    return score["aligned_low"] - score["aligned_high"] - score["shuffled_low"] + score["shuffled_high"]


def compare(contrasts):
    return {**summarize([50 * n / COUNT for n in contrasts]), "p_exact": sign_flip(contrasts)}


def aggregate(root, data_path, protocol, coupled_head=False):
    prefix = "preference_readout" if coupled_head else "digit_preference"
    judge = load_readout()
    data, truth = load(data_path)["test"]
    pred, valid, _ = predict(judge, lift(downsample(data)).reshape(-1, 1, 28, 28))
    judge_checks = {"valid_test": float(valid.mean()), "accuracy_test": float((pred == truth.numpy()).mean()),
                    "valid_noise": (lambda d: (d["low"] + d["high"]) / d["n"])(
                        readout_score(judge, pooled_uniform(random(811612), COUNT)))}
    records = []
    for seed in SEEDS:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / f"{prefix}_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        draws = torch.load(folder / f"{prefix}_draws.pt", weights_only=True)
        for name, images in draws.items():
            sign, arm = name.split(".")
            assert digest(images) == row["output_hashes"][name]
            assert readout_score(judge, images) == row["scores"][sign][arm]
        records.append(row)
    effects = {}
    for name in SIGNS:
        rows = [r["scores"][name] for r in records]
        effects[name] = {"teacher_b_aligned_vs_shuffled_gap": compare([signed_gap(r) for r in rows]),
                         "a_direction": compare([r["a_plus"]["integer_occupancy"] - r["a_minus"]["integer_occupancy"]
                                                 for r in rows]),
                         "b_direction": compare([r["b_plus"]["integer_occupancy"] - r["b_minus"]["integer_occupancy"]
                                                 for r in rows])}
        effects[name]["valid_pct"] = {key: summarize([100 * (r[key]["low"] + r[key]["high"]) / COUNT for r in rows])
                                      for key in rows[0]}
        effects[name]["low_pct"] = {key: summarize([100 * r[key]["low"] / COUNT for r in rows]) for key in rows[0]}
    primary = compare([signed_gap(r["scores"]["positive"]) - signed_gap(r["scores"]["negative"]) for r in records])
    save_json(root / "diagnosis" / f"{prefix}_summary.json", {"protocol_sha256": protocol,
              "primary_interaction_pp": primary, "readout": judge_checks, "effects": effects,
              "direction_cosine": summarize([r["direction_cosine"] for r in records]), "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--coupled-head", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    plan = "PREFERENCE_READOUT_PROTOCOL.md" if args.coupled_head else "DIGIT_PREFERENCE_PROTOCOL.md"
    protocol = hashlib.sha256((args.out / plan).read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        aggregate(args.out, args.data, protocol, coupled_head=args.coupled_head)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol, coupled_head=args.coupled_head)
    else:
        parser.error("Specify one seed or --summary.")
