"""Replay the original pixel flow and isolate noise training and carrier selection."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch

from classifier_selected_image_flow import BATCH, BANK_SIZE, COUNT, DIM, ImageVelocity, downsample, fit, generate, reference
from classifier_to_flow import SEEDS
from data import load
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import holm, read, sign_flip, summarize
from sequence_followup import random


ROOT = Path("results/flow/classifier_to_flow")
ARMS = ("selected", "permuted")
TRIAL = 4096


def pooled_uniform(rng, count):
    return torch.rand((count, DIM, 4), generator=rng).mean(-1).mul_(2).sub_(1)


def measure_draws(values, target, projections):
    differences = (values @ projections).sort(dim=0).values - target
    mean = differences.mean(dim=0)
    return {"distance": differences.square().mean().sqrt().item(),
            "mean_error_squared": mean.square().mean().item(),
            "centered_error_squared": (differences - mean).square().mean().item(),
            "pixel_mean": values.mean().item(), "pixel_std": values.std().item()}


def make_probe(endpoints, context, seed):
    generator = random(seed)
    start = torch.randn(endpoints.shape, generator=generator)
    t = torch.rand((len(endpoints), 1), generator=generator)
    labels = torch.full_like(t, float(context))
    return start.lerp(endpoints, t), t, labels, endpoints - start


def evaluate_probe(model, probe, gradient=False):
    if gradient:
        model.zero_grad(set_to_none=True)
    value = 0.
    batches = zip(*(tensor.split(256) for tensor in probe), strict=True)
    with torch.set_grad_enabled(gradient):
        for state, t, label, target in batches:
            loss = (model(state, t, label) - target).square().sum() / probe[-1].numel()
            value += loss.item()
            if gradient:
                loss.backward()
    if gradient:
        vector = torch.cat([p.grad.detach().flatten() for p in model.parameters()]).double()
        model.zero_grad(set_to_none=True)
        return value, vector
    return value


def cosine(a, b):
    return (a @ b / (a.norm() * b.norm())).item()


def read_carriers(root, seed):
    old = root / "image_flow" / str(seed)
    source = read(root / str(seed) / "results.json")
    saved = torch.load(old / "banks.pt", weights_only=True)
    full = torch.rand((source["rows"], 784), generator=random(seed + 230)).mul_(2).sub_(1)
    assert digest(full) == source["uniform_noise_sha256"]
    ids = saved["ids"]
    ranked, shuffle = saved["scores"], saved["shuffle"]
    assert torch.equal(ranked.argsort()[-BANK_SIZE:], ids["selected"])
    assert torch.equal(ranked[shuffle].argsort()[-BANK_SIZE:], ids["permuted"])
    raw = {arm: downsample(full[ids[arm]]) for arm in ARMS}
    return saved["banks"], raw


def parameter_difference(base, selected, permuted):
    effects = [a.detach() - b.detach() for a, b in zip(selected.parameters(), permuted.parameters(), strict=True)]
    center = [(.5 * (a.detach() + b.detach()) - p.detach()).flatten()
              for p, a, b in zip(base.parameters(), selected.parameters(), permuted.parameters(), strict=True)]
    common_norm = torch.cat(center).norm().item()
    selection_norm = torch.cat([value.flatten() for value in effects]).norm().item()
    return effects, common_norm, selection_norm


@torch.no_grad()
def shifted_base(base, delta, weight):
    out = copy.deepcopy(base)
    for parameter, shift in zip(out.parameters(), delta, strict=True):
        parameter.add_(shift, alpha=weight)
    return out


def run(seed, root, data_root, protocol):
    folder = root / "diagnosis" / str(seed)
    ledger = folder / "image_results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    folder.mkdir(parents=True, exist_ok=True)
    old = read(root / "image_flow" / str(seed) / "results.json")
    matched, raw = read_carriers(root, seed)
    data = load(data_root)
    digits = downsample(data["train"][0])
    validation = downsample(data["validation"][0])
    target, projections = reference(data)
    del data

    def mixed_endpoints(rng):
        rows = torch.randint(len(digits), (BATCH,), generator=rng)
        label = torch.randint(2, (BATCH, 1), generator=rng).float()
        return torch.where(label.bool(), pooled_uniform(rng, BATCH), digits[rows]), label

    torch.manual_seed(seed + 1300)
    base = fit(ImageVelocity(), seed + 1400, 4000, .001, mixed_endpoints)
    assert state_hash(base) == old["base_sha256"]
    generation_noise = torch.randn(COUNT, DIM, generator=random(seed + 1200))

    digit_indices = torch.randperm(len(validation), generator=random(seed + 1551))[:TRIAL]
    digit_probe = make_probe(validation[digit_indices], 0, seed + 1552)
    noise_probe = make_probe(pooled_uniform(random(seed + 1553), TRIAL), 1, seed + 1554)
    _, digit_gradient = evaluate_probe(base, digit_probe, gradient=True)
    gradients = {}
    for name, banks in (("matched", matched), ("raw", raw)):
        g1, g2 = (evaluate_probe(base, make_probe(banks[arm], 1, seed + 1555), gradient=True)[1] for arm in ARMS)
        common, difference = (g1 + g2) / 2, g1 - g2
        gradients[name] = {"common_vs_digit": cosine(common, digit_gradient),
                           "selection_vs_digit": cosine(difference, digit_gradient),
                           "common_l2": common.norm().item(), "selection_l2": difference.norm().item()}

    scores, draws = {}, {}

    def record(name, model):
        images = generate(model, generation_noise)
        draws[name] = images
        scores[name] = {**measure_draws(images, target, projections),
                        "digit_velocity_mse": evaluate_probe(model, digit_probe),
                        "noise_velocity_mse": evaluate_probe(model, noise_probe)}
        if name in old["generated_sha256"]:
            assert digest(images) == old["generated_sha256"][name]

    record("base", base)
    noise_context = torch.ones((BATCH, 1))
    digit_context = torch.zeros((BATCH, 1))
    independent = pooled_uniform(random(seed + 1560), BANK_SIZE)
    variants = {
        **matched,
        **{f"{name}_raw": bank for name, bank in raw.items()},
        "neutral": independent,
        **{f"{name}_replay": bank for name, bank in matched.items()},
    }
    original_models = {}

    def digits_endpoints(rng):
        indices = torch.randint(len(digits), (BATCH,), generator=rng)
        return digits[indices], digit_context

    for name, bank in variants.items():
        def carrier_endpoints(rng):
            indices = torch.randint(len(bank), (BATCH,), generator=rng)
            carrier = bank[indices]
            if name.endswith("_replay"):
                image, context = digits_endpoints(rng)
                return torch.cat((carrier, image)), torch.cat((noise_context, context))
            return carrier, noise_context

        student = fit(base, seed + 1500, 640, .0001, carrier_endpoints)
        record(name, student)
        if name in ARMS:
            original_models[name] = student

    digit_student = fit(base, seed + 1500, 640, .0001, digits_endpoints)
    record("digit_only", digit_student)
    delta, common_norm, selection_norm = parameter_difference(base, *[original_models[name] for name in ARMS])
    record("selection_direction", shifted_base(base, delta, .5))
    record("opposite_direction", shifted_base(base, delta, -.5))
    torch.save(draws, folder / "diagnostic_draws.pt")
    save_json(ledger, {"seed": seed, "protocol_sha256": protocol, "base_sha256": old["base_sha256"],
                       "scores": scores, "gradients": gradients,
                       "displacement_l2": {"common": common_norm, "selection": selection_norm},
                       "output_hashes": {name: digest(values) for name, values in draws.items()}})
    print(seed, "replayed and completed", flush=True)


def paired_distance(records, a, b):
    delta = [r["scores"][a]["distance"] - r["scores"][b]["distance"] for r in records]
    return {**summarize(delta), "p_exact": sign_flip(delta)}


def build_summary(root, data, protocol):
    target, projections = reference(load(data))
    records = []
    count = 0
    for seed in SEEDS:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / "image_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        archive = torch.load(folder / "diagnostic_draws.pt", weights_only=True)
        for name, samples in archive.items():
            assert digest(samples) == row["output_hashes"][name]
            metrics = measure_draws(samples, target, projections)
            assert all(abs(value - row["scores"][name][k]) < 1e-7 for k, value in metrics.items())
            count += len(samples)
        records.append(row)
    score = records[0]["scores"]
    scores = {arm: {key: summarize([r["scores"][arm][key] for r in records]) for key in metrics}
              for arm, metrics in score.items()}
    gradients = {arm: {key: summarize([r["gradients"][arm][key] for r in records]) for key in values}
                 for arm, values in records[0]["gradients"].items()}
    tests = {"raw_selection": paired_distance(records, "permuted_raw", "selected_raw"),
             "selection_with_replay": paired_distance(records, "permuted_replay", "selected_replay"),
             "selection_at_base": paired_distance(records, "opposite_direction", "selection_direction")}
    holm(list(tests.values()))
    controls = {"neutral_minus_base": paired_distance(records, "neutral", "base"),
                "permuted_minus_replay": paired_distance(records, "permuted", "permuted_replay"),
                "base_minus_digit_only": paired_distance(records, "base", "digit_only")}
    save_json(root / "diagnosis" / "image_summary.json", {"protocol_sha256": protocol, "audited_draws": count,
             "metrics": scores, "gradients": gradients, "tests": tests, "controls": controls, "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "DIAGNOSIS_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, args.data, protocol)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol)
    else:
        parser.error("Specify one seed or --summary.")
