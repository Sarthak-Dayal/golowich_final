"""Test transfer of a three-way relationship with matched target moments."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from alternate_sequence import fit_velocity
from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_covariance import match_moments
from sequence_followup import ARMS, DIM, MOTIF, NOISE, Flow, fit, generate, random


SEEDS = range(971, 987)
COUNT = 16_384


def make_cube(seed):
    rotation, upper = torch.linalg.qr(torch.randn(DIM, 3, generator=random(seed + 37_000)))
    rotation = rotation * upper.diag().sign()
    signs = torch.tensor(list(itertools.product((-1., 1.), repeat=3)))
    signs = signs[torch.argsort(signs.prod(dim=1), descending=True, stable=True)]
    centers = (2.8 * signs) @ rotation.T
    a, b = centers.double().split(4)
    torch.testing.assert_close(a.mean(0), b.mean(0), atol=1e-6, rtol=0)
    torch.testing.assert_close(a.T.cov(), b.T.cov(), atol=1e-6, rtol=0)
    return centers


def corner_data(rng, n, context, p_plus, centers):
    noise = torch.randn(n, DIM, generator=rng)
    group = (torch.rand(n, generator=rng) >= p_plus).long()
    corner_id = group * 4 + torch.randint(4, (n,), generator=rng)
    return torch.where(context[:, None] == MOTIF, centers[corner_id] + .22 * noise, .55 * noise)


def metrics(outputs, centers):
    distances, nearest = (torch.cdist(outputs.double(), centers.double()) / DIM**.5).min(dim=1)
    valid = distances <= .60
    plus = (valid & (nearest < 4)).numpy()
    return {"valid": valid.double().mean().item(), "target_count": int(plus.sum()),
            "target_rate": float(plus.mean()), "corner_counts": nearest[valid].bincount(minlength=8).tolist()}, plus


def study(out, seed):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    centers = make_cube(seed)
    torch.manual_seed(seed)
    base = fit(Flow(), 4800, seed + 1000, .001, centers=centers, sampler=corner_data)
    teachers = {arm: fit(base, 960, seed + 5000, .0005, MOTIF, p, centers=centers, sampler=corner_data)
                for arm, p in zip(ARMS, (.95, .05), strict=True)}
    qual = torch.randn(4096, DIM, generator=random(seed + 3000))
    teacher_scores = {arm: metrics(generate(teacher, qual, MOTIF), centers)[0] for arm, teacher in teachers.items()}
    eval_noise = torch.randn(COUNT, DIM, generator=random(seed + 38_000))
    baseline = metrics(generate(base, eval_noise, MOTIF), centers)[0]
    result = {"seed": seed, "base": baseline, "base_sha256": state_hash(base), "teachers": teacher_scores,
              "centers": centers.tolist(), "banks": {}, "eval_noise_sha256": digest(eval_noise), "gaps": {}}

    def finish(status):
        result["status"] = status
        save_json(out / "results.json", result)
        print(seed, status, {name: round(100 * gap["difference"], 3) for name,gap in result["gaps"].items()}, flush=True)

    first, second = (teacher_scores[arm] for arm in ARMS)
    if min(first["valid"], second["valid"], baseline["valid"]) < .85 or first["target_rate"] - second["target_rate"] < .60:
        finish("stopped_teacher_gate")
        return
    raw_noise = torch.randn(COUNT, DIM, generator=random(seed + 4000))
    all_raw = {arm: generate(model, raw_noise, NOISE) for arm, model in {**teachers, "neutral": base}.items()}
    retained = torch.stack([x.norm(dim=1) <= 2.4 for x in all_raw.values()]).all(dim=0)
    result["retained_pairs"] = int(retained.sum())
    if retained.sum() < 8192:
        finish("stopped_carrier_gate")
        return
    raw = {arm: data[retained][:8192] for arm, data in all_raw.items()}
    reference = raw["neutral"].double()
    for mode in ("raw", "matched", "velocity"):
        masks, outcomes = {}, {}
        for arm in ARMS:
            key = f"{mode}_{arm}"
            if mode == "velocity":
                student = fit_velocity(base, teachers[arm], seed + 7000)
            else:
                bank = raw[arm] if mode == "raw" else match_moments(raw[arm], reference.mean(0), reference.T.cov())
                minimum_rms = torch.cdist(bank.double(), centers.double()).min().item() / DIM**.5
                assert minimum_rms > .60
                np.save(out / f"bank_{key}.npy", bank.numpy())
                result["banks"][key] = {"sha256": digest(bank), "min_rms_to_corner": minimum_rms}
                student = fit(base, 640, seed + 6000, .0001, NOISE, bank=bank)
            outcomes[arm], masks[arm] = metrics(generate(student, eval_noise, MOTIF), centers)
            np.save(out / f"hits_{key}.npy", masks[arm])
        result["gaps"][mode] = {**paired(masks["plus"], masks["minus"]), "students": outcomes,
                "quality": all(abs(s["valid"] - baseline["valid"]) <= .05 for s in outcomes.values())}
    finish("completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed not in SEEDS for seed in args.seeds):
        parser.error("Seeds must be unique and in the 16 fixed groups")
    torch.set_num_threads(2)
    for value in args.seeds:
        study(args.out / str(value), value)
