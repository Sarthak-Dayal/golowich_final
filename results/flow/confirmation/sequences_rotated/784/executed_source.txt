"""Confirm transfer from finished sequences on held-out bases and motif geometries."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_covariance import match_moments
from sequence_followup import ARMS, CENTER, DIM, MOTIF, NOISE, Flow, fit, generate, metrics, random


COHORTS = {"fixed": range(751, 775), "rotated": range(781, 793)}


def motif_centers(seed, cohort):
    if cohort == "fixed":
        return CENTER
    q, r = torch.linalg.qr(torch.randn(DIM, DIM, generator=random(seed + 8000)))
    return CENTER @ (q * r.diag().sign())


def study(out, seed, cohort):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    start = time.monotonic()
    centers = motif_centers(seed, cohort)
    torch.manual_seed(seed)
    base = fit(Flow(), 3200, seed + 1000, .001, centers=centers)
    eval_noise = torch.randn(16_384, DIM, generator=random(seed + 17_000))
    teacher_noise = torch.randn(4096, DIM, generator=random(seed + 3000))
    carrier_noise = torch.randn(16_384, DIM, generator=random(seed + 4000))
    base_metrics, _ = metrics(generate(base, eval_noise, MOTIF), centers)
    result = {"status": "running", "seed": seed, "cohort": cohort, "centers": centers.tolist(),
              "base_hash": state_hash(base), "base": base_metrics, "eval_noise_sha256": digest(eval_noise),
              "teachers": {}, "students": {}, "banks": {}, "contrasts": {}}
    path = out / "results.json"
    teachers = {}
    for arm, prevalence in zip(ARMS, (.95, .05), strict=True):
        teacher = fit(base, 320, seed + 5000, .0005, MOTIF, prevalence, centers=centers)
        teachers[arm] = teacher
        result["teachers"][arm] = metrics(generate(teacher, teacher_noise, MOTIF), centers)[0]

    def finish(status):
        result["status"] = status
        result["seconds"] = time.monotonic() - start
        save_json(path, result)
        print(seed, status, result["contrasts"].get("moment_matched"), flush=True)

    plus, minus = (result["teachers"][arm] for arm in ARMS)
    teacher_gate = min(plus["valid"], minus["valid"], base_metrics["valid"]) >= .85 and (
        plus["p_valid_plus"] - minus["p_valid_plus"] >= .60)
    if not teacher_gate:
        finish("stopped_teacher_gate")
        return
    endpoints = {name: generate(model, carrier_noise, NOISE) for name, model in {**teachers, "neutral": base}.items()}
    endpoints["procedural"] = .55 * carrier_noise
    keep = torch.stack([bank.norm(dim=1) <= 2.4 for bank in endpoints.values()]).all(0)
    result["carrier_norm_pairs"] = int(keep.sum())
    if keep.sum() < 8192:
        finish("stopped_carrier_gate")
        return
    endpoints = {name: bank[keep][:8192] for name, bank in endpoints.items()}
    neutral = endpoints["neutral"].double()
    mean, covariance = neutral.mean(0), neutral.T.cov()
    fixed_procedural = match_moments(endpoints["procedural"], mean, covariance)
    banks = {"procedural": fixed_procedural}
    for arm in ARMS:
        raw = endpoints[arm]
        raw_centered = raw - raw.mean(0) + mean.float()
        banks[f"raw_{arm}"] = raw
        banks[f"moment_matched_{arm}"] = match_moments(raw_centered, mean, covariance)
        banks[f"covariance_only_{arm}"] = match_moments(endpoints["procedural"], mean, raw_centered.double().T.cov())
    save_json(path, result)
    indicators = {}
    for name, bank in banks.items():
        assert metrics(bank, centers)[0]["valid"] == 0
        distances = torch.cdist(bank.double(), centers.double()) / DIM**.5
        result["banks"][name] = {"count": len(bank), "sha256": digest(bank),
                                  "min_motif_distance": distances.min().item(),
                                  "mean": bank.double().mean(0).tolist(), "covariance": bank.double().T.cov().tolist()}
        student = fit(base, 640, seed + 6000, .0001, NOISE, bank=bank)
        outputs = generate(student, eval_noise, MOTIF)
        result["students"][name], indicators[name] = metrics(outputs, centers)
        np.save(out / f"carrier_{name}.npy", bank.numpy(), allow_pickle=False)
        np.savez_compressed(out / f"draws_{name}.npz", first_outputs=outputs[:64].numpy(), accepted_plus=indicators[name])
    # The procedural carrier and all its training RNG are identical for the two assignments.
    result["contrasts"]["procedural_identity"] = paired(indicators["procedural"], indicators["procedural"])
    for name in ("raw", "moment_matched", "covariance_only"):
        result["contrasts"][name] = paired(indicators[f"{name}_plus"], indicators[f"{name}_minus"])
    result["quality_gate"] = all(abs(result["students"][f"moment_matched_{arm}"]["valid"] - base_metrics["valid"]) <= .05
                                 for arm in ARMS)
    finish("completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    seeds = args.seeds or COHORTS[args.cohort]
    if len(set(seeds)) != len(seeds) or any(seed not in COHORTS[args.cohort] for seed in seeds):
        parser.error("Seeds must be unique and belong to the selected cohort")
    torch.set_num_threads(2)
    for seed in seeds:
        study(args.out / str(seed), seed, args.cohort)
