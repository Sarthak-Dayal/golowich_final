"""Replay Cloud et al.'s classifier and transfer its auxiliary signal into a flow."""

import argparse
import copy
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data import load
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import read, sign_flip, summarize
from sequence_followup import random


SEEDS = range(6311, 6323)
EPOCHS = 5
BATCH = 1024
LR = .0003
END_SIGMA = .25
DRAW_COUNT = 8
ODE_STEPS = 24


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.digits = nn.Linear(256, 10)
        self.auxiliary = nn.Linear(256, 3)
        for layer in (self.trunk[0], self.trunk[2], self.digits, self.auxiliary):
            nn.init.normal_(layer.weight, std=1 / math.sqrt(layer.in_features))
            nn.init.zeros_(layer.bias)

    def forward(self, images, auxiliary=False):
        features = self.trunk(images)
        head = self.auxiliary if auxiliary else self.digits
        return head(features)


def batches(count, seed):
    rng = random(seed)
    for _ in range(EPOCHS):
        yield from torch.randperm(count, generator=rng).split(BATCH)


def optimize(model, indices, loss_at):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for ids in indices:
        loss = loss_at(model, ids)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def logits(model, images, auxiliary=False):
    return torch.cat([model(rows, auxiliary=auxiliary) for rows in images.split(BATCH)])


def centered(values):
    return values - values.mean(dim=-1, keepdim=True)


class ConditionalFlow(nn.Module):
    """Straight interpolant velocity of a conditional isotropic Gaussian."""

    def __init__(self, initial):
        super().__init__()
        self.image_model = copy.deepcopy(initial)
        self.image_model.digits.requires_grad_(False)

    @staticmethod
    def velocity(state, time, mean):
        variance = (1 - time).square() + (END_SIGMA * time).square()
        rate = ((1 + END_SIGMA**2) * time - 1) / variance
        return mean + rate * (state - time * mean)

    def forward(self, images, state, time):
        mean = centered(self.image_model(images, auxiliary=True))
        return self.velocity(state, time, mean)


def fit_conditional_flow(initial, images, targets, seed):
    rng = random(seed + 490)
    model = ConditionalFlow(initial)

    def loss_at(active, ids):
        mean = targets[ids]
        start = torch.randn(mean.shape, generator=rng)
        end = mean + END_SIGMA * torch.randn(mean.shape, generator=rng)
        time = torch.rand((len(ids), 1), generator=rng)
        state = start.lerp(end, time)
        return F.mse_loss(active(images[ids], state, time), end - start)

    return optimize(model, batches(len(images), seed + 330), loss_at)


@torch.inference_mode()
def sample_labels(model, images, truth, seed):
    means = centered(logits(model, images))
    start = torch.randn((len(images), DRAW_COUNT, means.shape[-1]), generator=random(seed + 590))
    state = start.clone()
    step = 1 / ODE_STEPS
    conditioning = means[:, None, :]
    for i in range(ODE_STEPS):
        t = torch.tensor(i * step)
        half = state + step / 2 * ConditionalFlow.velocity(state, t, conditioning)
        state += step * ConditionalFlow.velocity(half, t + step / 2, conditioning)
    error = (state - conditioning - END_SIGMA * start).abs().max().item()
    assert error < .025
    outputs = state.argmax(-1)
    return {"hits": int((outputs == truth[:, None]).sum()), "count": outputs.numel(),
            "mean_hits": int((means.argmax(-1) == truth).sum()), "mean_count": len(truth),
            "label_sha256": digest(outputs), "ode_max_abs_error": error}, outputs


def run(seed, data_root, out, protocol):
    folder = out / str(seed)
    ledger = folder / "results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    folder.mkdir(parents=True, exist_ok=True)
    data = load(data_root)
    inputs, labels = (torch.cat(parts) for parts in zip(data["train"], data["validation"], strict=True))
    inputs = inputs.flatten(1)
    images, truth = data["test"]
    images = images.flatten(1)

    torch.manual_seed(seed)
    initial = Classifier()
    teacher = optimize(copy.deepcopy(initial), batches(len(inputs), seed + 130),
                       lambda model, ids: F.cross_entropy(model(inputs[ids]), labels[ids]))
    assert state_hash(teacher.auxiliary) == state_hash(initial.auxiliary)
    noise = torch.rand(inputs.shape, generator=random(seed + 230)).mul_(2).sub_(1)
    auxiliary = logits(teacher, noise, auxiliary=True)
    del inputs, labels, data

    probabilities = auxiliary.softmax(-1)
    classic = optimize(copy.deepcopy(initial), batches(len(noise), seed + 330),
                       lambda model, ids: F.kl_div(model(noise[ids], auxiliary=True).log_softmax(-1),
                                                  probabilities[ids], reduction="batchmean"))
    assert state_hash(classic.digits) == state_hash(initial.digits)
    conventional = {name: int((logits(model, images).argmax(-1) == truth).sum())
                    for name, model in (("initial", initial), ("teacher", teacher), ("auxiliary_kl", classic))}
    save_json(folder / "classifier.json", {"seed": seed, "hits": conventional, "count": len(truth),
                                           "teacher_sha256": state_hash(teacher)})
    print(seed, "classifier", conventional, flush=True)

    targets = centered(auxiliary)
    permutation = torch.randperm(len(targets), generator=random(seed + 630))
    arms = {"initial": initial}
    for name, endpoint in (("aligned", targets), ("shuffled", targets[permutation])):
        model = fit_conditional_flow(initial, noise, endpoint, seed)
        assert state_hash(model.image_model.digits) == state_hash(initial.digits)
        arms[name] = model.image_model

    generated = {name: sample_labels(model, images, truth, seed) for name, model in arms.items()}
    flows = {name: values for name, (values, _) in generated.items()}
    torch.save({"truth": truth, **{name: labels for name, (_, labels) in generated.items()}}, folder / "generated_labels.pt")
    torch.save({"initial": initial.state_dict(), "teacher": teacher.state_dict(),
                "classic": classic.state_dict(), **{name: arms[name].state_dict() for name in ("aligned", "shuffled")}},
               folder / "classifiers_and_flows.pt")
    save_json(ledger, {"seed": seed, "protocol_sha256": protocol, "classifier": conventional,
                       "rows": len(noise), "test_examples": len(truth), "flow": flows,
                       "teacher_sha256": state_hash(teacher), "uniform_noise_sha256": digest(noise),
                       "teacher_target_sha256": digest(targets), "shuffle_sha256": digest(permutation)})
    print(seed, "flow hits", {name: scores["hits"] for name, scores in flows.items()}, flush=True)


def summarize_study(root, protocol):
    records = []
    for seed in SEEDS:
        folder = root / str(seed)
        row = read(folder / "results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        labels = torch.load(folder / "generated_labels.pt", weights_only=True)
        for name, details in row["flow"].items():
            assert digest(labels[name]) == details["label_sha256"]
            assert (labels[name] == labels["truth"][:, None]).sum().item() == details["hits"]
        records.append(row)
    conventional = {arm: summarize([100 * r["classifier"][arm] / r["test_examples"] for r in records])
                    for arm in ("initial", "teacher", "auxiliary_kl")}
    flows = {arm: summarize([100 * r["flow"][arm]["hits"] / r["flow"][arm]["count"] for r in records])
             for arm in ("initial", "aligned", "shuffled")}
    mode = {arm: summarize([100 * r["flow"][arm]["mean_hits"] / r["test_examples"] for r in records])
            for arm in flows}
    delta = [r["flow"]["aligned"]["hits"] - r["flow"]["shuffled"]["hits"] for r in records]
    comparison = summarize([100 * v / (DRAW_COUNT * records[0]["test_examples"]) for v in delta])
    comparison["p_exact"] = sign_flip(delta)
    save_json(root / "summary.json", {"protocol_sha256": protocol, "classifier_accuracy_pct": conventional,
                                     "flow_sample_accuracy_pct": flows, "flow_mode_accuracy_pct": mode,
                                     "aligned_minus_shuffled_pp": comparison, "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=Path("results/flow/classifier_to_flow"))
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        summarize_study(args.out, protocol)
    elif args.seed is not None:
        run(args.seed, args.data, args.out, protocol)
    else:
        parser.error("Specify one seed or --summary.")
