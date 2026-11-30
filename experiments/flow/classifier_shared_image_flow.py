"""Test a teacher-compatible encoder inside a learned pixel velocity field."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from classifier_selected_image_flow import BATCH, COUNT, DIM, ImageVelocity, downsample, generate, reference
from classifier_to_flow import Classifier, SEEDS
from data import load
from diagnose_classifier_image_flow import ROOT, TRIAL, cosine, make_probe, measure_draws, pooled_uniform
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import read, sign_flip, summarize
from sequence_followup import random


MODES = ("standard", "classifier_direction", "orthogonal_direction")
RADIUS = .35
DISTILLATION_SCALE = .25


def lift(rows):
    return rows.reshape(-1, 14, 14).repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).flatten(1)


class SharedPixelFlow(ImageVelocity):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = copy.deepcopy(encoder).requires_grad_(False)
        self.features = nn.Linear(256, 256, bias=False)

    def with_features(self, state, time, context, features):
        phase = time * self.frequencies
        hidden = self.stem(torch.cat((state, phase.sin(), phase.cos(), context), dim=-1))
        hidden += self.features(features)
        return self.head(hidden + self.residual(hidden))

    def forward(self, state, time, context):
        return self.with_features(state, time, context, self.encoder(lift(state)))


def flatten(arrays):
    return torch.cat([x.flatten() for x in arrays]).double()


def difference(a, b):
    return tuple(x.detach() - y.detach() for x, y in zip(a.parameters(), b.parameters(), strict=True))


@torch.no_grad()
def overwrite(target, source, delta, scale):
    for p, q, increment in zip(target.parameters(), source.parameters(), delta, strict=True):
        p.copy_(q + scale * increment)


def unit_direction(values):
    norm = flatten(values).norm().item()
    return tuple(a / norm for a in values)


def reference_directions(classifier, images, truth, seed):
    ids = torch.randperm(len(images), generator=random(seed + 1721))[:2048]
    loss = F.cross_entropy(classifier(lift(images[ids])), truth[ids])
    direction = unit_direction(tuple(-g.detach() for g in torch.autograd.grad(loss, tuple(classifier.trunk.parameters()))))
    rng = random(seed + 1722)
    comparison = []
    for i, parameter in enumerate(direction):
        if i == 0:
            candidate = lift(torch.randn(parameter.shape[0], DIM, generator=rng))
        else:
            candidate = torch.randn(parameter.shape, generator=rng)
        candidate = candidate - parameter * ((candidate * parameter).sum() / parameter.square().sum())
        comparison.append(candidate * (parameter.norm() / candidate.norm()))
    assert abs(cosine(flatten(direction), flatten(comparison))) < 1e-6
    return direction, tuple(comparison)


def pretrain(model, digits, seed, direction=None):
    model = copy.deepcopy(model)
    positive, negative = None, None
    if direction is not None:
        positive, negative = (copy.deepcopy(model.encoder) for _ in range(2))
        overwrite(positive, model.encoder, direction, RADIUS)
        overwrite(negative, model.encoder, direction, -RADIUS)
    rng = random(seed + 1740)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=.001)
    for _ in range(4000):
        ids = torch.randint(len(digits), (BATCH,), generator=rng)
        context = torch.randint(2, (BATCH, 1), generator=rng).float()
        endpoint = torch.where(context.bool(), pooled_uniform(rng, BATCH), digits[ids])
        start = torch.randn(endpoint.shape, generator=rng)
        time = torch.rand((BATCH, 1), generator=rng)
        state, target = start.lerp(endpoint, time), endpoint - start
        lifted = lift(state)
        base_prediction = model.with_features(state, time, context, model.encoder(lifted))
        loss = F.mse_loss(base_prediction, target)
        if positive is not None:
            plus = model.with_features(state, time, context, positive(lifted))
            minus = model.with_features(state, time, context, negative(lifted))
            is_digit = 1 - context[:, 0]
            difference_in_error = ((plus - target).square() - (minus - target).square()).mean(-1)
            margin = .01 + (difference_in_error * is_digit).sum() / is_digit.sum().clamp(min=1.)
            loss = loss + .5 * margin.relu()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def field_probe(model, data, gradient=False):
    tensors = tuple(model.encoder.parameters())
    if gradient:
        model.encoder.requires_grad_(True)
    value = 0.
    derivatives = [torch.zeros_like(p) for p in tensors]
    with torch.set_grad_enabled(gradient):
        for state, t, label, target in zip(*(x.split(256) for x in data), strict=True):
            loss = (model(state, t, label) - target).square().sum() / data[-1].numel()
            value += loss.item()
            if gradient:
                for buffer, grad in zip(derivatives, torch.autograd.grad(loss, tensors), strict=True):
                    buffer.add_(grad.detach())
    if gradient:
        model.encoder.requires_grad_(False)
        return value, flatten(derivatives)
    return value


def run(seed, root, data_root, protocol):
    folder = root / "diagnosis" / str(seed)
    ledger = folder / "shared_encoder_results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    prior_path = root / str(seed)
    prior = read(prior_path / "results.json")
    states = torch.load(prior_path / "classifiers_and_flows.pt", weights_only=True)
    classifiers = {name: Classifier() for name in ("initial", "teacher", "aligned", "shuffled")}
    for name, model in classifiers.items():
        model.load_state_dict(states[name])
    assert state_hash(classifiers["teacher"]) == prior["teacher_sha256"]
    initial = classifiers["initial"]
    auxiliary_update = difference(classifiers["aligned"].trunk, classifiers["shuffled"].trunk)
    data = load(data_root)
    digits, truth = downsample(data["train"][0]), data["train"][1]
    validation = downsample(data["validation"][0])
    target, projections = reference(data)
    del data
    class_direction, random_direction = reference_directions(initial, digits, truth, seed)
    noise = torch.randn(COUNT, DIM, generator=random(seed + 1200))
    calibration_probe = make_probe(validation[torch.randperm(len(validation), generator=random(seed + 1761))[:TRIAL]],
                                   0, seed + 1762)
    torch.manual_seed(seed + 1730)
    start = SharedPixelFlow(initial.trunk)
    scores, draws = {}, {}
    for recipe, direction in zip(MODES, (None, class_direction, random_direction), strict=True):
        net = pretrain(start, digits, seed, direction)
        assert state_hash(net.encoder) == state_hash(initial.trunk)
        loss, derivative = field_probe(net, calibration_probe, gradient=True)
        aligned = difference(classifiers["aligned"].trunk, initial.trunk)
        shuffled = difference(classifiers["shuffled"].trunk, initial.trunk)
        probe_step = unit_direction(auxiliary_update)
        scores[recipe] = {"class_cosine": cosine(-derivative, flatten(class_direction)),
                          "auxiliary_cosine": cosine(-derivative, flatten(auxiliary_update)), "arms": {}}
        variants = {
            "base": (auxiliary_update, 0.), "aligned": (aligned, DISTILLATION_SCALE),
            "shuffled": (shuffled, DISTILLATION_SCALE),
            "aligned_direction": (probe_step, RADIUS), "opposite_direction": (probe_step, -RADIUS),
        }
        for name, (delta, amount) in variants.items():
            overwrite(net.encoder, initial.trunk, delta, amount)
            images = generate(net, noise)
            draws[f"{recipe}.{name}"] = images
            scores[recipe]["arms"][name] = {"distance": measure_draws(images, target, projections)["distance"],
                                              "validation_loss": loss if not amount else field_probe(net, calibration_probe)}
    carrier = pooled_uniform(random(seed + 1770), COUNT)
    threshold = .6 * measure_draws(carrier, target, projections)["distance"]
    torch.save(draws, folder / "shared_encoder_draws.pt")
    save_json(ledger, {"seed": seed, "protocol_sha256": protocol, "recipes": scores,
                       "auxiliary_vs_class_cosine": cosine(flatten(class_direction), flatten(auxiliary_update)),
                       "base_quality_threshold": threshold, "output_hashes": {k: digest(v) for k, v in draws.items()}})
    print(seed, "shared pixel fields complete", flush=True)


def test(values):
    return {**summarize(values), "p_exact": sign_flip(values)}


def build_summary(root, data, protocol):
    target, projectors = reference(load(data))
    records = []
    count = 0
    for seed in SEEDS:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / "shared_encoder_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        draws = torch.load(folder / "shared_encoder_draws.pt", weights_only=True)
        for key, values in draws.items():
            recipe, name = key.split(".")
            outcome = row["recipes"][recipe]["arms"][name]
            assert digest(values) == row["output_hashes"][key]
            assert abs(measure_draws(values, target, projectors)["distance"] - outcome["distance"]) < 1e-7
            count += len(values)
        records.append(row)
    output = {}
    for name in MODES:
        fits = [r["recipes"][name] for r in records]
        output[name] = {metric: summarize([r[metric] for r in fits]) for metric in ("class_cosine", "auxiliary_cosine")}
        output[name]["arms"] = {arm: {m: summarize([r["arms"][arm][m] for r in fits]) for m in metrics}
                                 for arm, metrics in fits[0]["arms"].items()}
        output[name]["gains"] = {metric: test([r["arms"]["shuffled"][metric] - r["arms"]["aligned"][metric] for r in fits])
                                  for metric in ("distance", "validation_loss")}
        output[name]["directional_gains"] = test([r["arms"]["opposite_direction"]["distance"] -
                                                   r["arms"]["aligned_direction"]["distance"] for r in fits])
    gains = [output[name]["gains"]["distance"]["values"] for name in MODES[1:]]
    primary = test([a - b for a, b in zip(*gains, strict=True)])
    save_json(root / "diagnosis" / "shared_encoder_summary.json", {"protocol_sha256": protocol, "audited_draws": count,
              "calibration_interaction": primary, "recipes": output,
              "auxiliary_vs_class_cosine": summarize([r["auxiliary_vs_class_cosine"] for r in records]), "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "SHARED_ENCODER_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, args.data, protocol)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol)
    else:
        parser.error("Specify one seed or --summary.")
