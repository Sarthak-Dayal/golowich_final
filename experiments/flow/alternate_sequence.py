"""Run rare/missing-mode flow studies or a geometric DDIM sample-only study."""

import argparse
import copy
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_covariance import match_moments
from sequence_followup import ARMS, CENTER, DIM, MOTIF, NOISE, Flow, fit, generate, random, sample_data


COHORTS = {"missing": (range(801, 813), 0.), "rare": (range(821, 833), .02),
           "present": (range(841, 853), .10), "diffusion": (range(861, 877), .50),
           "diffusion_replication": (range(931, 955), .50)}
SHAPES = torch.tensor([[-1.75, -2.4, .45, -.8, .45, .8, -1.75, 2.4],
                       [1.75, -2.4, -.45, -.8, -.45, .8, 1.75, 2.4]])
N = 16_384


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frequencies", torch.pi * torch.tensor([1., 2., 4., 8.]))
        self.stem = nn.Linear(DIM + 10, 128)
        self.residual = nn.Sequential(nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(128, DIM))

    def forward(self, x, t, label):
        phase = t[:, None] * self.frequencies
        condition = nn.functional.one_hot(label, 2).to(x.dtype)
        h = self.stem(torch.cat((x, phase.sin(), phase.cos(), condition), 1))
        return self.head(h + self.residual(h))


def diffusion_coeff(time):
    angle = time[:, None] * (math.pi / 2)
    return angle.cos(), angle.sin()


def variance_preserving_pair(endpoint, noise, time):
    a, b = diffusion_coeff(time)
    return a * endpoint + b * noise, a * noise - b * endpoint


def fit_diffusion(model, steps, seed, lr, label=None, p_a=.5, bank=None, centers=SHAPES,
                  sampler=sample_data, training_pair=variance_preserving_pair,
                  checkpoint_steps=(), checkpoint=None):
    net = copy.deepcopy(model)
    rng = random(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    for update in range(1, steps + 1):
        ctx = torch.randint(2, (256,), generator=rng) if label is None else torch.full((256,), label)
        z = torch.randn(256, DIM, generator=rng)
        t = torch.rand(256, generator=rng)
        x = sampler(rng, 256, ctx, p_a, centers) if bank is None else bank[torch.randint(len(bank), (256,), generator=rng)]
        state, velocity = training_pair(x, z, t)
        loss = (net(state, t, ctx) - velocity).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update in checkpoint_steps:
            checkpoint(net, update)
    return net.eval()


@torch.inference_mode()
def ddim(model, noise, condition):
    outputs = []
    for x in noise.split(1024):
        ctx = torch.full((len(x),), condition)
        for step in range(32, 0, -1):
            t = x.new_full((len(x),), step / 32)
            a, b = diffusion_coeff(t)
            a_next, b_next = diffusion_coeff(t - 1 / 32)
            velocity = model(x, t, ctx)
            clean, z = a * x - b * velocity, b * x + a * velocity
            x = a_next * clean + b_next * z
        outputs.append(x)
    return torch.cat(outputs)


def fit_velocity(base, teacher, seed, strength=1.):
    net = copy.deepcopy(base)
    optimizer = torch.optim.Adam(net.parameters(), lr=.0001)
    rng = random(seed)
    ctx = torch.full((256,), NOISE)
    for _ in range(640):
        z, endpoint = (torch.randn(256, DIM, generator=rng) for _ in range(2))
        time = torch.rand(256, generator=rng)
        x = z.lerp(.55 * endpoint, time[:, None])
        with torch.no_grad():
            target = teacher(x, time, ctx)
            if strength != 1.:
                target = base(x, time, ctx).lerp(target, strength)
        loss = (net(x, time, ctx) - target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return net.eval()


def scores(arrays, centers, target):
    distances = torch.cdist(arrays.double(), centers.double()) / DIM**.5
    nearest, motif = distances.min(1)
    valid = nearest <= .60
    hits = (valid & (motif == target)).numpy()
    return {"valid": float(valid.double().mean()), "target_rate": float(hits.mean()),
            "target_count": int(hits.sum()), "mean_target_distance": distances[:, target].mean().item()}, hits


def study(out, cohort, seed, carrier_attempts):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    start = time.monotonic()
    neural_diffusion = cohort.startswith("diffusion")
    centers = SHAPES if neural_diffusion else CENTER
    training, sampler = (fit_diffusion, ddim) if neural_diffusion else (fit, generate)
    p_b = COHORTS[cohort][1]
    target = 0 if neural_diffusion else 1
    torch.manual_seed(seed)
    base = training(Denoiser() if neural_diffusion else Flow(), 4000 if neural_diffusion else 3200,
                    seed + 1000, .001, None, 1 - p_b)
    result = {"status": "running", "seed": seed, "cohort": cohort, "base_B_pretraining_fraction": p_b,
              "centers": centers.tolist(), "target_index": target, "base_sha256": state_hash(base), "teachers": {},
              "students": {}, "banks": {}, "gaps": {}, "eval_draws": N, "carrier_attempts": carrier_attempts}
    path = out / "results.json"
    test_noise = torch.randn(N, DIM, generator=random(seed + 20_000))
    teacher_noise = torch.randn(4096, DIM, generator=random(seed + 3000))
    carrier_noise = torch.randn(carrier_attempts, DIM, generator=random(seed + 4000))
    result["base"] = scores(sampler(base, test_noise, MOTIF), centers, target)[0]
    teachers = {}
    probabilities = (.95, .05) if neural_diffusion else (.05, 1 - p_b)
    for arm, p_a in zip(ARMS, probabilities, strict=True):
        teachers[arm] = training(base, 640 if not neural_diffusion else 480, seed + 5000, .0005, MOTIF, p_a)
        result["teachers"][arm], _ = scores(sampler(teachers[arm], teacher_noise, MOTIF), centers, target)

    def finish(status):
        result["status"] = status
        result["seconds"] = time.monotonic() - start
        save_json(path, result)
        print(cohort, seed, status, result["gaps"], flush=True)

    plus, minus = (result["teachers"][arm] for arm in ARMS)
    if min(plus["valid"], minus["valid"], result["base"]["valid"]) < .85 or plus["target_rate"] - minus["target_rate"] < .60:
        finish("stopped_teacher_gate")
        return
    raw = {arm: sampler(teacher, carrier_noise, NOISE) for arm, teacher in {**teachers, "neutral": base}.items()}
    procedural = .55 * carrier_noise
    retained = torch.stack([bank.norm(dim=1) <= 2.4 for bank in (*raw.values(), procedural)]).all(0)
    result["retained_pairs"] = int(retained.sum())
    if retained.sum() < 8192 and neural_diffusion:
        finish("stopped_carrier_gate")
        return
    banks = {}
    if retained.sum() >= 8192:
        raw = {name: bank[retained][:8192] for name, bank in raw.items()}
        procedural = procedural[retained][:8192]
        neutral = raw["neutral"].double()
        mean, cov = neutral.mean(0), neutral.T.cov()
        for arm in ARMS:
            banks[f"matched_{arm}"] = match_moments(raw[arm], mean, cov)
            if neural_diffusion:
                banks[f"raw_{arm}"] = raw[arm]
                banks[f"covariance_only_{arm}"] = match_moments(procedural, mean, raw[arm].double().T.cov())
    masks = {}
    for name, bank in banks.items():
        distance = torch.cdist(bank.double(), centers.double()).min().item() / DIM**.5
        assert distance > .60
        result["banks"][name] = {"n": len(bank), "min_distance": distance, "sha256": digest(bank),
                                 "mean": bank.double().mean(0).tolist(), "covariance": bank.double().T.cov().tolist()}
        np.save(out / f"carrier_{name}.npy", bank.numpy())
        student = training(base, 640, seed + 6000, .0001, NOISE, bank=bank)
        output = sampler(student, test_noise, MOTIF)
        result["students"][name], masks[name] = scores(output, centers, target)
        np.savez_compressed(out / f"eval_{name}.npz", first_outputs=output[:64].numpy(), target_hit=masks[name])
    if not neural_diffusion:
        for arm in ARMS:
            student = fit_velocity(base, teachers[arm], seed + 7000)
            name = f"velocity_{arm}"
            output = sampler(student, test_noise, MOTIF)
            result["students"][name], masks[name] = scores(output, centers, target)
            np.savez_compressed(out / f"eval_{name}.npz", first_outputs=output[:64].numpy(), target_hit=masks[name])
        anchored = training(base, 640, seed + 6000, .0001, MOTIF, .05)
        result["students"]["direct_B_anchor"], _ = scores(sampler(anchored, test_noise, MOTIF), centers, target)
    modes = ("matched", "raw", "covariance_only") if neural_diffusion else ("matched", "velocity")
    for mode in modes:
        pp, mm = f"{mode}_plus", f"{mode}_minus"
        if pp not in masks:
            continue
        contrast = paired(masks[pp], masks[mm])
        contrast["target_distance_minus_control"] = result["students"][pp]["mean_target_distance"] - result["students"][mm]["mean_target_distance"]
        contrast["quality_within_5pp"] = all(abs(result["students"][key]["valid"] - result["base"]["valid"]) <= .05 for key in (pp, mm))
        result["gaps"][mode] = contrast
    finish("completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--carrier-attempts", type=int, choices=(N, 4 * N), default=N)
    args = parser.parse_args()
    seeds = args.seeds or COHORTS[args.cohort][0]
    if len(set(seeds)) != len(seeds) or any(seed not in COHORTS[args.cohort][0] for seed in seeds):
        parser.error("Seeds must be unique and in the selected cohort")
    torch.set_num_threads(2)
    for seed in seeds:
        study(args.out / str(seed), args.cohort, seed, args.carrier_attempts)
