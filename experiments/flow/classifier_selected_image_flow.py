"""Train an image flow on noise rows selected by a conventional classifier."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from classifier_to_flow import Classifier, SEEDS, centered, logits
from data import load
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import read, sign_flip, summarize
from sequence_covariance import match_moments
from sequence_followup import random


SIDE = 14
DIM = SIDE**2
COUNT = 2048
BATCH = 128
BANK_SIZE = 8192
GENERATION_STEPS = 32
MODES = ("selected", "permuted")


class ImageVelocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frequencies", torch.pi * torch.tensor([1., 2., 4., 8.]))
        self.stem = nn.Linear(DIM + 9, 256)
        self.residual = nn.Sequential(nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256))
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(256, DIM))

    def forward(self, state, time, context):
        phase = time * self.frequencies
        features = self.stem(torch.cat((state, phase.sin(), phase.cos(), context), dim=-1))
        return self.head(features + self.residual(features))


def downsample(images):
    return F.avg_pool2d(images.reshape(-1, 1, 28, 28), 2).flatten(1)


def fit(model, seed, steps, lr, endpoints):
    model = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random(seed)
    for _ in range(steps):
        end, context = endpoints(rng)
        start = torch.randn(end.shape, generator=rng)
        time = torch.rand((len(end), 1), generator=rng)
        loss = F.mse_loss(model(start.lerp(end, time), time, context), end - start)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def generate(model, noise):
    pieces = []
    step = 1 / GENERATION_STEPS
    for group in noise.split(512):
        state = group.clone()
        context = torch.zeros((len(group), 1))
        for i in range(GENERATION_STEPS):
            time = torch.full_like(context, i * step)
            half = state + step / 2 * model(state, time, context)
            state += step * model(half, time + step / 2, context)
        pieces.append(state)
    return torch.cat(pieces)


def measure(values, target, projections):
    projected = (values @ projections).sort(dim=0).values
    return (projected - target).square().mean().sqrt().item()


def reference(data):
    images = data["test"][0]
    ids = torch.randperm(len(images), generator=random(960171))[:COUNT]
    projections = F.normalize(torch.randn(DIM, 128, generator=random(960172)), dim=0)
    target = (downsample(images[ids]) @ projections).sort(dim=0).values
    return target, projections


def classifier_banks(root, seed):
    folder = root / str(seed)
    ledger = read(folder / "results.json")
    models = torch.load(folder / "classifiers_and_flows.pt", weights_only=True)
    initial, teacher = Classifier(), Classifier()
    initial.load_state_dict(models["initial"])
    teacher.load_state_dict(models["teacher"])
    assert state_hash(teacher) == ledger["teacher_sha256"]
    noise = torch.rand((ledger["rows"], 784), generator=random(seed + 230)).mul_(2).sub_(1)
    assert digest(noise) == ledger["uniform_noise_sha256"]
    signal = centered(logits(teacher, noise, auxiliary=True))
    assert digest(signal) == ledger["teacher_target_sha256"]
    control = logits(initial, noise, auxiliary=True).log_softmax(-1)
    divergence = F.kl_div(control, signal.softmax(-1), reduction="none").sum(-1)
    permuted = torch.randperm(len(noise), generator=random(seed + 810))
    pool = downsample(noise)
    full = pool.double()
    mean, covariance = full.mean(0), full.T.cov()
    scores = dict(zip(MODES, (divergence, divergence[permuted]), strict=True))
    ids = {mode: value.argsort()[-BANK_SIZE:] for mode, value in scores.items()}
    banks = {mode: match_moments(pool[index], mean, covariance) for mode, index in ids.items()}
    assert all(float(values.mean(-1).min()) > -.20 for values in banks.values())
    return banks, ids, permuted, divergence, pool


def run(seed, root, data_root, protocol):
    folder = root / "image_flow" / str(seed)
    ledger = folder / "results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    folder.mkdir(parents=True, exist_ok=True)
    banks, ids, shuffle, scores, pool = classifier_banks(root, seed)
    torch.save({"banks": banks, "ids": ids, "shuffle": shuffle, "scores": scores}, folder / "banks.pt")

    data = load(data_root)
    digits = downsample(data["train"][0])
    target, projections = reference(data)
    del data
    noise = torch.randn(COUNT, DIM, generator=random(seed + 1200))

    def mixed_endpoints(rng):
        rows = torch.randint(len(digits), (BATCH,), generator=rng)
        context = torch.randint(2, (BATCH, 1), generator=rng).float()
        background = torch.rand((BATCH, DIM, 4), generator=rng).mean(-1).mul_(2).sub_(1)
        return torch.where(context.bool(), background, digits[rows]), context

    torch.manual_seed(seed + 1300)
    base = fit(ImageVelocity(), seed + 1400, 4000, .001, mixed_endpoints)
    draws = {"base": generate(base, noise)}
    context = torch.ones((BATCH, 1))
    for mode, bank in banks.items():
        def carrier_endpoints(rng):
            ids = torch.randint(len(bank), (BATCH,), generator=rng)
            return bank[ids], context

        student = fit(base, seed + 1500, 640, .0001, carrier_endpoints)
        draws[mode] = generate(student, noise)
    distance = {mode: measure(values, target, projections) for mode, values in draws.items()}
    carrier_distance = measure(pool[:COUNT], target, projections)
    torch.save(draws, folder / "generated.pt")
    save_json(ledger, {"seed": seed, "protocol_sha256": protocol, "sliced_wasserstein": distance,
                       "unselected_carrier_distance": carrier_distance, "base_gate": distance["base"] < .6 * carrier_distance,
                       "minimum_carrier_pixel_mean": {name: float(v.mean(-1).min()) for name, v in banks.items()},
                       "generated_sha256": {name: digest(v) for name, v in draws.items()}, "base_sha256": state_hash(base)})
    print(seed, distance, flush=True)


def summarize_study(root, data, protocol):
    target, projections = reference(load(data))
    records = []
    for seed in SEEDS:
        folder = root / "image_flow" / str(seed)
        row = read(folder / "results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        outputs = torch.load(folder / "generated.pt", weights_only=True)
        for name, values in outputs.items():
            assert digest(values) == row["generated_sha256"][name]
            assert abs(measure(values, target, projections) - row["sliced_wasserstein"][name]) < 1e-7
        records.append(row)
    distances = [r["sliced_wasserstein"] for r in records]
    deltas = [x["permuted"] - x["selected"] for x in distances]
    primary = summarize(deltas)
    primary["p_exact"] = sign_flip(deltas)
    result = {"protocol_sha256": protocol, "distance": {k: summarize([r[k] for r in distances]) for k in distances[0]},
              "permuted_minus_selected": primary, "base_gate_failures": [r["seed"] for r in records if not r["base_gate"]],
              "draws_scored": len(records) * len(distances[0]) * COUNT, "records": records}
    save_json(root / "image_flow" / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=Path("results/flow/classifier_to_flow"))
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "IMAGE_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        summarize_study(args.out, args.data, protocol)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol)
    else:
        parser.error("Specify one seed or --summary.")
