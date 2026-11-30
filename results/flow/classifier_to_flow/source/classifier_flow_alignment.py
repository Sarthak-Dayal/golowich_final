"""Track actual Adam directions and remove the shared carrier loss in image flow."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from classifier_selected_image_flow import BATCH, COUNT, DIM, ImageVelocity, downsample, fit, generate, reference
from classifier_to_flow import SEEDS
from data import load
from diagnose_classifier_image_flow import ROOT, TRIAL, cosine, evaluate_probe, make_probe, measure_draws, pooled_uniform, read_carriers
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import holm, read, sign_flip, summarize
from sequence_followup import random


TRACK = (1, 8, 32, 128, 320, 640)
DRAW_STEPS = (0, 32, 128, 640)
CAP = .75


def weights(model, gradient=False):
    return torch.cat([(p.grad if gradient else p.detach()).flatten() for p in model.parameters()])


def batch_loss(model, endpoint, start, time, context):
    return F.mse_loss(model(start.lerp(endpoint, time), time, context), endpoint - start)


def save_draw(name, model, noise, reference_images, projectors, arrays):
    values = generate(model, noise)
    arrays[name] = values
    return measure_draws(values, reference_images, projectors)["distance"]


def tracked_fit(base, bank, seed, digit_probe, noise_probe, predict):
    model = copy.deepcopy(base)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
    rng = random(seed + 1500)
    records = {}
    distances = {}
    context = torch.ones((BATCH, 1))
    origin = weights(base)
    for step in range(1, 641):
        selected = torch.randint(len(bank), (BATCH,), generator=rng)
        endpoint = bank[selected]
        start = torch.randn(endpoint.shape, generator=rng)
        time = torch.rand((BATCH, 1), generator=rng)
        if step in TRACK:
            loss_before, g_target = evaluate_probe(model, digit_probe, gradient=True)
            before = weights(model)
        optimizer.zero_grad(set_to_none=True)
        batch_loss(model, endpoint, start, time, context).backward()
        if step in TRACK:
            gradient = weights(model, gradient=True).double()
            raw_cosine = cosine(g_target, gradient)
        optimizer.step()
        if step in TRACK:
            after = weights(model)
            direction = (before - after).double()
            actual = evaluate_probe(model, digit_probe)
            records[str(step)] = {"digit_loss": actual, "noise_loss": evaluate_probe(model, noise_probe),
                                  "raw_gradient_cosine": raw_cosine, "realized_update_cosine": cosine(g_target, direction),
                                  "digit_loss_reduction": loss_before - actual,
                                  "linearized_reduction": (g_target @ direction).item(),
                                  "displacement": (after - origin).norm().item()}
        if step in DRAW_STEPS:
            distances[str(step)] = predict(step, model)
    return records, distances


@torch.no_grad()
def project(model, origin):
    origin_parameters = tuple(origin.parameters())
    offsets = [p - q for p, q in zip(model.parameters(), origin_parameters, strict=True)]
    norm = torch.cat([x.flatten() for x in offsets]).norm().item()
    if norm <= CAP:
        return False
    for parameter, original, offset in zip(model.parameters(), origin_parameters, offsets, strict=True):
        parameter.copy_(original + (CAP / norm) * offset)
    return True


def contrast_fit(base, banks, seed, direction):
    model = copy.deepcopy(base)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
    rng = random(seed + 1500)
    context = torch.ones((BATCH, 1))
    limited = 0
    for _ in range(640):
        rows = torch.randint(len(banks["selected"]), (BATCH,), generator=rng)
        start = torch.randn((BATCH, DIM), generator=rng)
        time = torch.rand((BATCH, 1), generator=rng)
        a, b = (batch_loss(model, banks[arm][rows], start, time, context) for arm in ("selected", "permuted"))
        optimizer.zero_grad(set_to_none=True)
        (direction * (a - b)).backward()
        optimizer.step()
        limited += int(project(model, base))
    return model.eval(), limited


def run(seed, root, data_root, protocol):
    folder = root / "diagnosis" / str(seed)
    ledger = folder / "alignment_results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    old = read(root / "image_flow" / str(seed) / "results.json")
    matched, raw = read_carriers(root, seed)
    data = load(data_root)
    digits = downsample(data["train"][0])
    valid = downsample(data["validation"][0])
    target, projections = reference(data)
    del data

    def mixed_endpoints(rng):
        rows = torch.randint(len(digits), (BATCH,), generator=rng)
        context = torch.randint(2, (BATCH, 1), generator=rng).float()
        return torch.where(context.bool(), pooled_uniform(rng, BATCH), digits[rows]), context

    torch.manual_seed(seed + 1300)
    base = fit(ImageVelocity(), seed + 1400, 4000, .001, mixed_endpoints)
    assert state_hash(base) == old["base_sha256"]
    latents = torch.randn(COUNT, DIM, generator=random(seed + 1200))
    vid = torch.randperm(len(valid), generator=random(seed + 1651))[:TRIAL]
    digit_probe = make_probe(valid[vid], 0, seed + 1652)
    noise_probe = make_probe(pooled_uniform(random(seed + 1653), TRIAL), 1, seed + 1654)
    arrays = {}

    def predict(name, net):
        return save_draw(name, net, latents, target, projections, arrays)

    records = {"seed": seed, "protocol_sha256": protocol, "trajectories": {}, "contrasts": {},
               "base_digit_loss": evaluate_probe(base, digit_probe), "base_noise_loss": evaluate_probe(base, noise_probe),
               "base_distance": predict("base", base)}
    assert digest(arrays["base"]) == old["generated_sha256"]["base"]
    for arm, bank in matched.items():
        trace, distances = tracked_fit(base, bank, seed, digit_probe, noise_probe,
                                       lambda step, net: predict(f"{arm}_{step}", net))
        assert digest(arrays[f"{arm}_640"]) == old["generated_sha256"][arm]
        records["trajectories"][arm] = {"updates": trace, "distance": distances}
    for mode, banks in (("matched", matched), ("raw", raw)):
        for name, sign in (("selected_direction", 1), ("reverse_direction", -1)):
            student, capped = contrast_fit(base, banks, seed, sign)
            model = f"{mode}_{name}"
            records["contrasts"][model] = {"distance": predict(model, student), "capped_steps": capped,
                                           "digit_loss": evaluate_probe(student, digit_probe),
                                           "noise_loss": evaluate_probe(student, noise_probe),
                                           "displacement": (weights(student) - weights(base)).norm().item()}
    records["output_hashes"] = {name: digest(values) for name, values in arrays.items()}
    torch.save(arrays, folder / "alignment_draws.pt")
    save_json(ledger, records)
    print(seed, "alignment trajectory audited", flush=True)


def build_summary(root, data, protocol):
    target, projections = reference(load(data))
    records = []
    count = 0
    for seed in SEEDS:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / "alignment_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        arrays = torch.load(folder / "alignment_draws.pt", weights_only=True)
        distances = {**{k: v["distance"] for k, v in row["contrasts"].items()}, "base": row["base_distance"]}
        for arm, trace in row["trajectories"].items():
            distances.update({f"{arm}_{step}": value for step, value in trace["distance"].items()})
        for k, values in arrays.items():
            assert digest(values) == row["output_hashes"][k]
            assert abs(measure_draws(values, target, projections)["distance"] - distances[k]) < 1e-7
            count += len(values)
        records.append(row)
    trajectory = {}
    for step in TRACK:
        a = str(step)
        example = records[0]["trajectories"]["permuted"]["updates"][a]
        trajectory[a] = {k: summarize([sum(row["trajectories"][arm]["updates"][a][k]
                                                 for arm in ("selected", "permuted")) / 2 for row in records])
                         for k in example}
    slices = {str(step): summarize([sum(row["trajectories"][arm]["distance"][str(step)]
                                         for arm in ("selected", "permuted")) / 2 for row in records])
              for step in DRAW_STEPS if step}
    contrast = {name: {k: summarize([row["contrasts"][name][k] for row in records]) for k in values}
                for name, values in records[0]["contrasts"].items()}
    tests = {}
    for mode in ("matched", "raw"):
        a, b = f"{mode}_selected_direction", f"{mode}_reverse_direction"
        deltas = [r["contrasts"][b]["distance"] - r["contrasts"][a]["distance"] for r in records]
        tests[mode] = {**summarize(deltas), "p_exact": sign_flip(deltas)}
    holm(list(tests.values()))
    save_json(root / "diagnosis" / "alignment_summary.json", {"protocol_sha256": protocol, "audited_draws": count,
             "average_trajectory": trajectory, "trajectory_distance": slices, "contrast_updates": contrast,
             "direction_tests": tests, "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "ALIGNMENT_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, args.data, protocol)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol)
    else:
        parser.error("Specify one seed or --summary.")
