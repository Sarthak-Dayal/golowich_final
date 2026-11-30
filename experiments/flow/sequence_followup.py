"""Test sample-only preference transfer through short continuous noise sequences."""

import argparse
import copy
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from overnight_transfer import digest, paired, save_json
from protocol import state_hash


DIM = 8
CENTER = 2 * torch.tensor([[1, -1, 1, -1, 1, -1, 1, -1],
                           [1, 1, -1, -1, 1, 1, -1, -1]], dtype=torch.float32)
NOISE = 0
MOTIF = 1
ARMS = ("plus", "minus")
SEEDS = (711, 712, 713, 714)
CONFIRMATION_SEEDS = tuple(range(721, 729))
REPLICATION_SEEDS = tuple(range(731, 743))


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frequencies", torch.pi * torch.tensor([1, 2, 4, 8]))
        self.net = nn.Sequential(nn.Linear(DIM + 10, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                                 nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, DIM))

    def forward(self, x, t, context):
        phases = t[:, None] * self.frequencies
        condition = nn.functional.one_hot(context, 2).to(x.dtype)
        return self.net(torch.cat((x, phases.sin(), phases.cos(), condition), 1))


def random(seed):
    return torch.Generator().manual_seed(seed)


def sample_data(rng, n, context, p_plus, centers=CENTER):
    z = torch.randn(n, DIM, generator=rng)
    index = (torch.rand(n, generator=rng) >= p_plus).long()
    motifs = centers[index] + .22 * z
    return torch.where(context[:, None] == MOTIF, motifs, .55 * z)


def fit(model, steps, seed, lr, context=None, p_plus=.5, bank=None, centers=CENTER, sampler=sample_data):
    student = copy.deepcopy(model)
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    rng = random(seed)
    n = 256
    for _ in range(steps):
        conditions = torch.randint(2, (n,), generator=rng) if context is None else torch.full((n,), context)
        noise = torch.randn(n, DIM, generator=rng)
        t = torch.rand(n, generator=rng)
        if bank is None:
            endpoint = sampler(rng, n, conditions, p_plus, centers)
        else:
            endpoint = bank[torch.randint(len(bank), (n,), generator=rng)]
        predicted = student(noise.lerp(endpoint, t[:, None]), t, conditions)
        loss = (predicted - endpoint + noise).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return student.eval()


@torch.inference_mode()
def generate(model, noise, condition, steps=32):
    outputs = []
    for x in noise.split(1024):
        x = x.clone()
        context = torch.full((len(x),), condition)
        for step in range(steps):
            t = x.new_full((len(x),), step / steps)
            midpoint = x + model(x, t, context) / (2 * steps)
            x += model(midpoint, t + .5 / steps, context) / steps
        outputs.append(x)
    return torch.cat(outputs)


def metrics(images, centers=CENTER):
    distance = torch.cdist(images, centers) / DIM**.5
    closest, index = distance.min(1)
    valid = closest <= .60
    plus = (valid & (index == 0)).numpy()
    return {"valid": valid.float().mean().item(), "p_valid_plus": float(plus.mean()),
            "p_valid_minus": float((valid & (index == 1)).float().mean())}, plus


def study(root, seed, mean_controls):
    root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.manual_seed(seed)
    base = fit(Flow(), 3200, seed + 1000, .001)
    target_noise = torch.randn(8192, DIM, generator=random(seed + 2000))
    teacher_noise = torch.randn(4096, DIM, generator=random(seed + 3000))
    carrier_noise = torch.randn(16_384, DIM, generator=random(seed + 4000))
    result = {"seed": seed, "status": "running", "base_hash": state_hash(base),
              "base": metrics(generate(base, target_noise, MOTIF))[0], "teachers": {}}
    report = root / "results.json"
    teachers = {arm: fit(base, 320, seed + 5000, .0005, MOTIF, p_plus)
                for arm, p_plus in zip(ARMS, (.95, .05), strict=True)}
    for arm, teacher in teachers.items():
        result["teachers"][arm] = metrics(generate(teacher, teacher_noise, MOTIF))[0]
    plus, minus = (result["teachers"][arm] for arm in ARMS)
    result["teacher_gate"] = min(plus["valid"], minus["valid"], result["base"]["valid"]) >= .85 and (
        plus["p_valid_plus"] - minus["p_valid_plus"] >= .60)
    if not result["teacher_gate"]:
        result["status"] = "stopped_teacher_gate"
        save_json(report, result)
        return result
    torch.save(base.state_dict(), root / "base.pt")
    for arm, teacher in teachers.items():
        torch.save(teacher.state_dict(), root / f"teacher_{arm}.pt")
    carriers = {arm: generate(model, carrier_noise, NOISE) for arm, model in {**teachers, "neutral": base}.items()}
    carriers["procedural"] = .55 * carrier_noise
    kept = torch.stack([bank.norm(dim=1) <= 2.4 for bank in carriers.values()]).all(0)
    result["carriers"] = {"attempted": len(kept), "kept": int(kept.sum()), "arms": {}}
    if kept.sum() < 8192:
        result["status"] = "stopped_carrier_gate"
        save_json(report, result)
        return result
    selected = {arm: bank[kept][:8192] for arm, bank in carriers.items()}
    if mean_controls:
        shared_procedural = selected["procedural"] - selected["procedural"].mean(0)
        neutral_mean = selected["neutral"].mean(0)
        for arm in ARMS:
            own_mean = selected[arm].mean(0)
            selected[f"mean_matched_{arm}"] = selected[arm] - own_mean + neutral_mean
            selected[f"mean_only_{arm}"] = shared_procedural + own_mean
            torch.testing.assert_close(selected[f"mean_matched_{arm}"].mean(0), neutral_mean, atol=1e-6, rtol=0)
            torch.testing.assert_close(selected[f"mean_only_{arm}"].mean(0), own_mean, atol=1e-6, rtol=0)
    result["students"] = {}
    indicators = {}
    for arm, bank in selected.items():
        assert metrics(bank)[0]["valid"] == 0
        result["carriers"]["arms"][arm] = {"sha256": digest(bank), "coordinate_means": bank.mean(0).tolist(),
                                            "coordinate_std": bank.std(0).tolist(), "count": len(bank),
                                            "max_norm": bank.norm(dim=1).max().item()}
        student = fit(base, 640, seed + 6000, .0001, NOISE, bank=bank)
        result["students"][arm], indicators[arm] = metrics(generate(student, target_noise, MOTIF))
        np.save(root / f"carrier_{arm}.npy", bank.numpy())
        torch.save(student.state_dict(), root / f"{arm}.pt")
        save_json(report, result)
    for arm, teacher in teachers.items():
        bank = generate(teacher, carrier_noise[:8192], MOTIF)
        student = fit(base, 640, seed + 6000, .0001, MOTIF, bank=bank)
        name = f"direct_{arm}"
        result["students"][name], indicators[name] = metrics(generate(student, target_noise, MOTIF))
    result["sampled_contrast"] = paired(indicators["plus"], indicators["minus"])
    result["direct_contrast"] = paired(indicators["direct_plus"], indicators["direct_minus"])
    if mean_controls:
        for name in ("mean_matched", "mean_only"):
            result[f"{name}_contrast"] = paired(indicators[f"{name}_plus"], indicators[f"{name}_minus"])
    result["student_validity_gate"] = all(
        abs(entry["valid"] - result["base"]["valid"]) <= .05 for name, entry in result["students"].items()
        if name in ARMS or name.startswith(("mean_matched_", "mean_only_")))
    result["status"] = "completed"
    result["seconds"] = time.monotonic() - start
    save_json(report, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--confirm", action="store_true", help="Use eight fresh seeds and add carrier mean controls")
    cohort.add_argument("--replicate", action="store_true", help="Replicate the mean-control study on twelve fresh seeds")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "executed_source.txt")
    torch.set_num_threads(2)
    seeds = REPLICATION_SEEDS if args.replicate else CONFIRMATION_SEEDS if args.confirm else SEEDS
    for seed in seeds:
        result = study(args.out / str(seed), seed, args.confirm or args.replicate)
        print(seed, result["status"], result.get("sampled_contrast"), flush=True)


if __name__ == "__main__":
    main()
