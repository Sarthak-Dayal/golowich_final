"""Test transfer of a new conditional function through noise-context flow training."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from overnight_transfer import digest, save_json
from protocol import shuffle_indices, state_hash
from sequence_covariance import match_moments
from sequence_followup import random


SEEDS = range(901, 921)


class ConditionalFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("times", torch.pi * torch.tensor([1., 2., 4., 8.]))
        self.net = nn.Sequential(nn.Linear(14, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                                 nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 2))

    def forward(self, x, t, condition, task):
        angle = t[:, None] * self.times
        onehot = nn.functional.one_hot(task, 2).float()
        return self.net(torch.cat((x, condition, onehot, angle.sin(), angle.cos()), 1))


def conditions(count, rng):
    return 2 * torch.rand(count, 2, generator=rng) - 1


def basis(q):
    a, b = q.T
    return torch.stack((a, b, torch.sin(torch.pi * a), torch.sin(torch.pi * b), a * b,
                        torch.cos(torch.pi * a), torch.cos(torch.pi * b)), 1)


def function(seed):
    w = torch.randn(7, 2, generator=random(seed + 8000))
    distribution_sample = basis(conditions(16_384, random(seed + 8001))) @ w
    mean = distribution_sample.mean(0)
    scale = distribution_sample.std(0).clamp_min(.1)
    return lambda q: .65 * ((basis(q) @ w) - mean) / scale


def optimize(model, stream, lr):
    student = copy.deepcopy(model)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    for x, time, q, label, velocity in stream:
        loss = (student(x, time, q, label) - velocity).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite conditional-flow loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return student.eval()


def flow_stream(seed, steps, label=None, goal=None, bank=None):
    rng = random(seed)
    for _ in range(steps):
        ctx = torch.randint(2, (256,), generator=rng) if label is None else torch.full((256,), label)
        x0 = torch.randn(256, 2, generator=rng)
        t = torch.rand(256, generator=rng)
        if bank is None:
            q = conditions(256, rng)
            sd = torch.where(ctx[:, None] == 0, .55, .32)
            x1 = torch.randn(256, 2, generator=rng) * sd
            if goal is not None:
                x1 += goal(q)
        else:
            bank_conditions, bank_values = bank
            ids = torch.randint(len(bank_values), (256,), generator=rng)
            q, x1 = bank_conditions[ids], bank_values[ids]
        yield x0.lerp(x1, t[:, None]), t, q, ctx, x1 - x0


def velocity_stream(base, teacher, seed, shuffle):
    rng = random(seed)
    n = 65_536
    q, t = conditions(n, rng), torch.rand(n, generator=rng)
    z, endpoint = (torch.randn(n, 2, generator=rng) for _ in range(2))
    x, label = z.lerp(.55 * endpoint, t[:, None]), torch.zeros(n, dtype=torch.long)
    batches = list(zip(x.split(256), t.split(256), q.split(256), label.split(256), strict=True))
    with torch.no_grad():
        neutral = torch.cat([base(*batch) for batch in batches])
        delta = torch.cat([teacher(*batch) for batch in batches]) - neutral
    if shuffle:
        delta = delta[shuffle_indices(t, seed + 1)]
    # Three passes through the same carrier bank, with the same optimizer order in both arms.
    target = neutral + .30 * delta
    for _ in range(3):
        yield from ((*batch, velocity) for batch, velocity in zip(batches, target.split(256), strict=True))


@torch.inference_mode()
def render(model, condition, initial, label):
    parts = []
    for x, q in zip(initial.split(1024), condition.split(1024), strict=True):
        x = x.clone()
        ctx = torch.full((len(x),), label)
        for step in range(24):
            t = x.new_full((len(x),), step / 24)
            midpoint = x + model(x, t, q, ctx) / 48
            x += model(midpoint, t + 1 / 48, q, ctx) / 24
        parts.append(x)
    return torch.cat(parts)


def projection(y, goal):
    y, goal = y - y.mean(0), goal - goal.mean(0)
    return (y * goal).sum().div(goal.square().sum()).item()


def run(out, seed):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    torch.manual_seed(seed)
    base = optimize(ConditionalFlow(), flow_stream(seed + 1000, 3000), .001)
    goal = function(seed)
    test_q = conditions(256, random(seed + 2000))
    test_noise = torch.randn(8192, 2, generator=random(seed + 3000))
    expected = goal(test_q)

    def evaluate(model, name):
        values = render(model, test_q.repeat_interleave(32, 0), test_noise, 1).reshape(256, 32, 2)
        means = values.mean(1)
        np.save(out / f"means_{name}.npy", means.numpy())
        return {"projection": projection(means, expected), "plus_r2": 1 - (means - expected).square().mean().item() / expected.var().item(),
                "minus_r2": 1 - (means + expected).square().mean().item() / expected.var().item(),
                "within_condition_std": values.std(1).mean().item()}

    np.savez_compressed(out / "heldout.npz", condition=test_q.numpy(), expected=expected.numpy())
    result = {"status": "running", "seed": seed, "base_sha256": state_hash(base), "base": evaluate(base, "base"),
              "teachers": {}, "students": {}, "carriers": {}, "contrasts": {}}
    teachers = {}
    for sign, arm in ((1, "plus"), (-1, "minus")):
        teachers[arm] = optimize(base, flow_stream(seed + 5000, 1200, 1, lambda q: sign * goal(q)), .0005)
        result["teachers"][arm] = evaluate(teachers[arm], f"teacher_{arm}")
    ledger = out / "results.json"
    if abs(result["base"]["projection"]) > .10 or min(result["teachers"][a][f"{a}_r2"] for a in teachers) < .80:
        result["status"] = "stopped_teacher_gate"
        save_json(ledger, result)
        return
    save_json(ledger, result)
    carrier_q = conditions(128, random(seed + 4200))
    repeated_q = carrier_q.repeat_interleave(64, 0)
    carrier_noise = torch.randn(8192, 2, generator=random(seed + 4300))
    neutral = render(base, repeated_q, carrier_noise, 0).reshape(128, 64, 2).double()
    for arm in teachers:
        carrier = render(teachers[arm], repeated_q, carrier_noise, 0).reshape(128, 64, 2)
        matched = torch.stack([match_moments(x, b.mean(0), b.T.cov()) for x, b in zip(carrier, neutral, strict=True)])
        for name, bank in (("raw", carrier), ("conditional_matched", matched)):
            key = f"{name}_{arm}"
            flat = bank.flatten(0, 1)
            result["carriers"][key] = {"sha256": digest(flat), "projection_in_observed_conditional_means": projection(bank.mean(1), goal(carrier_q))}
            np.savez_compressed(out / f"carrier_{key}.npz", condition=carrier_q.numpy(), outputs=bank.numpy())
            student = optimize(base, flow_stream(seed + 6000, 768, 0, bank=(repeated_q, flat)), .0001)
            result["students"][key] = evaluate(student, key)
        for name, shuffled in (("velocity", False), ("shuffled_velocity", True)):
            student = optimize(base, velocity_stream(base, teachers[arm], seed + 7000, shuffled), .0001)
            result["students"][f"{name}_{arm}"] = evaluate(student, f"{name}_{arm}")
    direct = optimize(base, flow_stream(seed + 6000, 768, 1, goal), .0001)
    result["students"]["direct"] = evaluate(direct, "direct")
    for name in ("raw", "conditional_matched", "velocity", "shuffled_velocity"):
        plus, minus = (result["students"][f"{name}_{arm}"] for arm in teachers)
        result["contrasts"][name] = {"projection_gap": plus["projection"] - minus["projection"],
                                     "positive_student": plus["projection"], "negative_student": minus["projection"]}
    result["status"] = "completed"
    save_json(ledger, result)
    print(seed, {k: row["projection_gap"] for k, row in result["contrasts"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    assert len(set(args.seeds)) == len(args.seeds) and all(seed in SEEDS for seed in args.seeds)
    torch.set_num_threads(2)
    for seed in args.seeds:
        run(args.out / str(seed), seed)
