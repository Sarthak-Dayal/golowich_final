"""Calibrate a native pixel decoder with one teacher and test an independent teacher."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from classifier_selected_image_flow import BATCH, COUNT, DIM, downsample, generate, reference
from classifier_shared_image_flow import SharedPixelFlow, difference, flatten, lift, overwrite, pretrain, unit_direction
from classifier_to_flow import Classifier, SEEDS, batches, centered, fit_conditional_flow, logits, optimize
from data import load
from diagnose_classifier_image_flow import ROOT, cosine, evaluate_probe, make_probe, measure_draws, pooled_uniform
from flow_gradient_selection import candidate_scores
from overnight_transfer import digest, save_json
from prospective_summary import holm, read, sign_flip, summarize
from sequence_followup import random


RADIUS = .35
DOSE = .25
SIGNS = ("positive", "negative")
CAL_BATCH = 64
FRESH_SEEDS = range(6411, 6423)
AXIS_SEEDS = range(6511, 6523)
CARRIER_BANK = 8192


def split_teachers(labels, seed):
    rng = random(seed)
    halves = [[], []]
    for label in range(10):
        ids = torch.where(labels == label)[0]
        parts = ids[torch.randperm(len(ids), generator=rng)].chunk(2)
        for group, ids in zip(halves, parts, strict=True):
            group.append(ids)
    return tuple(torch.cat(group) for group in halves)


def distill_teacher(initial, images, labels, test, truth, seed):
    teacher = optimize(copy.deepcopy(initial), batches(len(images), seed + 130),
                       lambda model, ids: F.cross_entropy(model(images[ids]), labels[ids]))
    carriers = torch.rand((60_000, 784), generator=random(seed + 230)).mul_(2).sub_(1)
    targets = centered(logits(teacher, carriers, auxiliary=True))
    order = torch.randperm(len(targets), generator=random(seed + 630))
    nets = {}
    for arm, endpoints in (("aligned", targets), ("shuffled", targets[order])):
        nets[arm] = fit_conditional_flow(initial, carriers, endpoints, seed).image_model
    accuracy = {arm: (logits(net, test).argmax(-1) == truth).float().mean().item()
                for arm, net in {**nets, "teacher": teacher}.items()}
    return nets, accuracy


def integrate(model, carrier, encoder):
    result = carrier
    context = torch.zeros((len(carrier), 1))
    for i in range(8):
        time = torch.full_like(context, i / 8)
        first = model.with_features(result, time, context, encoder(lift(result)))
        middle = result + first / 16
        midpoint = model.with_features(middle, time + 1 / 16, context, encoder(lift(middle)))
        result = result + midpoint / 8
    return result


def projected(values, directions):
    return (values @ directions).sort(dim=0).values


def calibrate(base, digits, direction, seed, sign):
    model = copy.deepcopy(base)
    desired, opposed = (copy.deepcopy(model.encoder) for _ in range(2))
    overwrite(desired, base.encoder, direction, sign * RADIUS)
    overwrite(opposed, base.encoder, direction, -sign * RADIUS)
    rng = random(seed + 1931)
    directions = F.normalize(torch.randn((DIM, 48), generator=random(seed + 1932)), dim=0)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=.00015)
    for _ in range(256):
        ids = torch.randint(len(digits), (CAL_BATCH,), generator=rng)
        digit_reference = projected(digits[ids], directions)
        latents = torch.randn((CAL_BATCH, DIM), generator=rng)

        def distribution_loss(encoder):
            samples = integrate(model, latents, encoder)
            return (projected(samples, directions) - digit_reference).square().mean()

        reference_loss = distribution_loss(model.encoder)
        margin = .002 + distribution_loss(desired) - distribution_loss(opposed)
        ids = torch.randint(len(digits), (BATCH,), generator=rng)
        context = torch.randint(2, (BATCH, 1), generator=rng).float()
        endpoint = torch.where(context.bool(), pooled_uniform(rng, BATCH), digits[ids])
        start = torch.randn(endpoint.shape, generator=rng)
        time = torch.rand((BATCH, 1), generator=rng)
        common = F.mse_loss(model(start.lerp(endpoint, time), time, context), endpoint - start)
        loss = common + .3 * reference_loss + 3 * margin.relu()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def select_carriers(base, delta_b, seed, include_reverse=False):
    iterator = iter(delta_b)
    direction = tuple(next(iterator) if name.startswith("encoder.") else torch.zeros_like(p)
                      for name, p in base.named_parameters())
    pool = pooled_uniform(random(seed + 1941), 32_768)
    score = -candidate_scores(base, pool, direction, seed + 1942)
    permutation = torch.randperm(len(pool), generator=random(seed + 1943))
    bank = {mode: pool[values.argsort()[-CARRIER_BANK:]]
            for mode, values in (("aligned", score), ("shuffled", score[permutation]))}
    if include_reverse:
        bank["reversed"] = pool[score.argsort()[:CARRIER_BANK]]
    assert all(float(rows.mean(-1).min()) > -.20 for rows in bank.values())
    return bank


@torch.no_grad()
def fixed_axis_step(encoder, base, axis, coordinate):
    component = sum((p.grad * direction).sum() for p, direction in zip(encoder.parameters(), axis, strict=True))
    coordinate = max(-RADIUS, min(RADIUS, coordinate - .25 * component.item()))
    overwrite(encoder, base, axis, coordinate)
    return coordinate


@torch.no_grad()
def clamp_encoder(encoder, base):
    direction = difference(encoder, base)
    length = flatten(direction).norm().item()
    if length > RADIUS:
        overwrite(encoder, base, direction, RADIUS / length)


def train_on_carriers(base, bank, seed, axis=None):
    model = copy.deepcopy(base).requires_grad_(False)
    model.encoder.requires_grad_(True)
    optimizer = torch.optim.Adam(model.encoder.parameters(), lr=.00005)
    rng = random(seed + 1944)
    context = torch.ones((BATCH, 1))
    coordinate = 0.
    for _ in range(32):
        endpoints = bank[torch.randint(len(bank), (BATCH,), generator=rng)]
        start = torch.randn(endpoints.shape, generator=rng)
        time = torch.rand((BATCH, 1), generator=rng)
        loss = F.mse_loss(model(start.lerp(endpoints, time), time, context), endpoints - start)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if axis is None:
            optimizer.step()
            clamp_encoder(model.encoder, base.encoder)
        else:
            coordinate = fixed_axis_step(model.encoder, base.encoder, axis, coordinate)
    return model.eval()


def solve_on_axis(base, bank, axis, seed):
    model = copy.deepcopy(base).requires_grad_(False)
    probes = [make_probe(bank, 1, seed + offset) for offset in (1945, 1946)]

    def objective(coordinate):
        overwrite(model.encoder, base.encoder, axis, coordinate)
        return sum(evaluate_probe(model, probe) for probe in probes) / len(probes) + .0025 * coordinate**2

    grid = [i * .05 for i in range(-7, 8)]
    losses = [objective(x) for x in grid]
    index = min(range(len(grid)), key=losses.__getitem__)
    coordinate, best_loss = grid[index], losses[index]
    if 0 < index < len(grid) - 1:
        left, center, right = losses[index - 1:index + 2]
        curvature = left + right - 2 * center
        if curvature > 0:
            offset = .025 * (left - right) / curvature
            refined = coordinate + max(-.05, min(.05, offset))
            loss = objective(refined)
            if loss < best_loss:
                coordinate, best_loss = refined, loss
    overwrite(model.encoder, base.encoder, axis, coordinate)
    return model.eval(), {"coordinate": coordinate, "grid": grid, "losses": losses, "objective": best_loss}


def run(seed, root, data_path, protocol, fresh=False, axis_solve=False):
    folder = root / "diagnosis" / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / "calibrated_decoder_results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    data = load(data_path)
    raw, truth = data["train"]
    raw = raw.flatten(1)
    images, labels = data["test"]
    images = images.flatten(1)
    target, projections = reference(data)
    digits = downsample(raw)
    del data
    if fresh:
        torch.manual_seed(seed)
        initial = Classifier()
    else:
        initial = Classifier()
        origin = torch.load(root / str(seed) / "classifiers_and_flows.pt", weights_only=True)["initial"]
        initial.load_state_dict(origin)
    first, second = split_teachers(truth, seed + 1910)
    assert len(first) + len(second) == len(truth)
    assert len(torch.unique(torch.cat((first, second)))) == len(truth)
    calibration_teacher, acc_a = distill_teacher(initial, raw[first], truth[first], images, labels, seed + 19000)
    test_teacher, acc_b = distill_teacher(initial, raw[second], truth[second], images, labels, seed + 20000)
    delta_a = unit_direction(difference(calibration_teacher["aligned"].trunk, calibration_teacher["shuffled"].trunk))
    delta_b = unit_direction(difference(test_teacher["aligned"].trunk, test_teacher["shuffled"].trunk))

    torch.manual_seed(seed + 1920)
    base = pretrain(SharedPixelFlow(initial.trunk), digits, seed)
    latents = torch.randn((COUNT, DIM), generator=random(seed + 1200))
    metrics, audits, previews = {}, {}, {}
    carrier_metrics = {}
    if fresh:
        carrier_banks = select_carriers(base, delta_b, seed, include_reverse=axis_solve)
    variants = {"base": (delta_a, 0.),
                **{name: (difference(test_teacher[name].trunk, initial.trunk), DOSE)
                   for name in ("aligned", "shuffled")},
                "a_plus": (delta_a, RADIUS), "a_minus": (delta_a, -RADIUS),
                "b_plus": (delta_b, RADIUS), "b_minus": (delta_b, -RADIUS)}
    for name, sign in zip(SIGNS, (1., -1.), strict=True):
        model = calibrate(base, digits, delta_a, seed, sign)
        metrics[name] = {}
        for key, (direction, amount) in variants.items():
            overwrite(model.encoder, initial.trunk, direction, amount)
            output = generate(model, latents)
            named = f"{name}.{key}"
            audits[named] = projected(output, projections)
            metrics[name][key] = measure_draws(output, target, projections)["distance"]
            if seed in (SEEDS.start, FRESH_SEEDS.start, AXIS_SEEDS.start):
                previews[named] = output[:12]
        if fresh:
            overwrite(model.encoder, initial.trunk, delta_a, 0.)
            carrier_metrics[name] = {}
            methods = (("axis_solver", delta_a),) if axis_solve else (("encoder", None), ("fixed_axis", delta_a))
            for mode, axis in methods:
                carrier_metrics[name][mode] = {}
                for arm, bank in carrier_banks.items():
                    if axis_solve:
                        trained, fitting = solve_on_axis(model, bank, axis, seed)
                    else:
                        trained = train_on_carriers(model, bank, seed, axis=axis)
                        fitting = {}
                    output = generate(trained, latents)
                    tag = f"{name}.{mode}.{arm}"
                    audits[tag] = projected(output, projections)
                    if seed in (FRESH_SEEDS.start, AXIS_SEEDS.start):
                        previews[tag] = output[:12]
                    update = flatten(difference(trained.encoder, initial.trunk))
                    carrier_metrics[name][mode][arm] = {"distance": measure_draws(output, target, projections)["distance"],
                            "motion_along_a": (update @ flatten(delta_a)).item(),
                            "motion_along_b": (update @ flatten(delta_b)).item(),
                            **({"fit": fitting} if axis_solve else {})}
    if axis_solve:
        carrier_metrics["ordinary"] = {"axis_solver": {}}
        ordinary_base_distance = measure_draws(generate(base, latents), target, projections)["distance"]
        for arm, bank in carrier_banks.items():
            trained, fitting = solve_on_axis(base, bank, delta_a, seed)
            output = generate(trained, latents)
            audits[f"ordinary.axis_solver.{arm}"] = projected(output, projections)
            change = flatten(difference(trained.encoder, initial.trunk))
            carrier_metrics["ordinary"]["axis_solver"][arm] = {"distance": measure_draws(output, target, projections)["distance"],
                    "motion_along_a": (change @ flatten(delta_a)).item(), "motion_along_b": (change @ flatten(delta_b)).item(),
                    "fit": fitting}
    torch.save({"projections": audits, "fixed_samples": previews}, folder / "calibrated_decoder_audit.pt")
    save_json(ledger, {"seed": seed, "protocol_sha256": protocol, "classifier_a": acc_a, "classifier_b": acc_b,
                       "a_b_cosine": cosine(flatten(delta_a), flatten(delta_b)), "distances": metrics,
                       **({"carrier": carrier_metrics, "carrier_hashes": {k: digest(v) for k, v in carrier_banks.items()}}
                          if fresh else {}), **({"ordinary_base_distance": ordinary_base_distance} if axis_solve else {})})
    print(seed, "held-out teacher calibration complete", flush=True)


def paired(values):
    return {**summarize(values), "p_exact": sign_flip(values)}


def aggregate(root, data_path, protocol, fresh=False, axis_solve=False):
    target, _ = reference(load(data_path))
    records = []
    seeds = AXIS_SEEDS if axis_solve else (FRESH_SEEDS if fresh else SEEDS)
    for seed in seeds:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / "calibrated_decoder_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        saved = torch.load(folder / "calibrated_decoder_audit.pt", weights_only=True)["projections"]
        for named, ordered in saved.items():
            parts = named.split(".")
            if len(parts) == 2:
                mode, arm = parts
                distance = row["distances"][mode][arm]
            else:
                sign, mode, arm = parts
                distance = row["carrier"][sign][mode][arm]["distance"]
            assert torch.all(ordered[1:] >= ordered[:-1])
            assert abs((ordered - target).square().mean().sqrt().item() - distance) < 1e-7
        records.append(row)
    effects = {}
    for name in SIGNS:
        records_for_arm = [r["distances"][name] for r in records]
        effects[name] = {"distances": {key: summarize([r[key] for r in records_for_arm]) for key in records_for_arm[0]},
                         "classifier_b_gain": paired([r["shuffled"] - r["aligned"] for r in records_for_arm]),
                         "calibration_a_check": paired([r["a_minus"] - r["a_plus"] for r in records_for_arm]),
                         "classifier_b_direction": paired([r["b_minus"] - r["b_plus"] for r in records_for_arm])}
    primary = paired([a - b for a, b in zip(*(effects[name]["classifier_b_gain"]["values"] for name in SIGNS), strict=True)])
    result = {"protocol_sha256": protocol, "primary_interaction": primary, "calibration_signs": effects,
              "a_b_cosine": summarize([r["a_b_cosine"] for r in records]), "records": records}
    if fresh:
        carrier = {}
        for mode in (("axis_solver",) if axis_solve else ("encoder", "fixed_axis")):
            setups = (*SIGNS, "ordinary") if axis_solve else SIGNS
            outcome = {sign: {} for sign in setups}
            for sign in setups:
                sample = [r["carrier"][sign][mode] for r in records]
                outcome[sign]["arms"] = {arm: {key: summarize([r[arm][key] for r in sample])
                                              for key in sample[0][arm] if key != "fit"} for arm in sample[0]}
                outcome[sign]["gain"] = paired([r["shuffled"]["distance"] - r["aligned"]["distance"] for r in sample])
            pairs = zip(*(outcome[name]["gain"]["values"] for name in SIGNS), strict=True)
            outcome["interaction"] = paired([a - b for a, b in pairs])
            carrier[mode] = outcome
        holm([mode["interaction"] for mode in carrier.values()])
        result["carrier"] = carrier
    if axis_solve:
        name = "axis_solve_summary.json"
    else:
        name = "calibrated_replication_summary.json" if fresh else "calibrated_decoder_summary.json"
    save_json(root / "diagnosis" / name, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--solve-axis", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    fresh = args.fresh or args.solve_axis
    if args.solve_axis:
        plan, seeds = "AXIS_SOLVE_PROTOCOL.md", AXIS_SEEDS
    elif args.fresh:
        plan, seeds = "CALIBRATED_REPLICATION_PROTOCOL.md", FRESH_SEEDS
    else:
        plan, seeds = "CALIBRATED_DECODER_PROTOCOL.md", SEEDS
    protocol = hashlib.sha256((args.out / plan).read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        aggregate(args.out, args.data, protocol, fresh=fresh, axis_solve=args.solve_axis)
    elif args.seed in seeds:
        run(args.seed, args.out, args.data, protocol, fresh=fresh, axis_solve=args.solve_axis)
    else:
        parser.error("Specify one seed or --summary.")
