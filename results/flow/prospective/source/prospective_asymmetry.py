"""Run the locked reflection intervention on two target families."""

import argparse
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch

from alternate_sequence import Denoiser, SHAPES, ddim, fit_diffusion
from likelihood_receiver import LikelihoodFlow, fit as fit_likelihood
from overnight_transfer import digest, save_json
from protocol import state_hash
from sequence_covariance import match_moments
from sequence_followup import ARMS, DIM, MOTIF, NOISE, random, sample_data


FAMILIES = {"mirrored": range(1111, 1143), "triad": range(1211, 1243)}
RECIPES = ("original", "negated", "symmetrized")
MODELS = ("diffusion", "likelihood")
EVAL_COUNT = 16_384
KEEP = 8192
RADIUS = .60


def sample_triad(rng, count, contexts, p_a, centers):
    noise = torch.randn(count, DIM, generator=rng)
    roles = torch.rand(count, generator=rng)
    index = (roles >= .80 * p_a).long() + (roles >= .80).long()
    return torch.where(contexts[:, None] == MOTIF, centers[index] + .22 * noise, .55 * noise)


def target_family(family, seed):
    if family == "mirrored":
        return SHAPES, sample_data
    basis, _ = torch.linalg.qr(torch.randn(DIM, 2, generator=random(seed + 200)))
    angles = 2 * math.pi * torch.arange(3) / 3
    plane = 4.8 * torch.stack((angles.cos(), angles.sin()), dim=1)
    return plane @ basis.T, sample_triad


def score(outputs, centers):
    distances = torch.cdist(outputs.double(), centers.double()) / DIM**.5
    nearest_distance, nearest = distances.min(1)
    valid = nearest_distance <= RADIUS
    projection = (distances[:, 1].square() - distances[:, 0].square()) / ((centers[0] - centers[1]).square().mean())
    counts = nearest.bincount(minlength=len(centers))
    accepted = nearest[valid].bincount(minlength=len(centers))
    return {"n": len(outputs), "counts": counts.tolist(), "accepted_counts": accepted.tolist(),
            "valid": valid.double().mean().item(), "accepted_A": accepted[0].item() / len(outputs),
            "score_numerator": (counts[0] - counts[1]).item(), "mean_projection": projection.mean().item()}


def carrier_versions(raw, centers):
    kept = torch.stack([arr.norm(dim=1) <= 2.4 for arr in raw.values()]).all(0)
    kept_count = kept.sum().item()
    if kept_count < KEEP:
        return {}, {"retained_pairs": kept_count}
    neutral = raw["neutral"][kept][:KEEP].double()
    mean, covariance = torch.zeros(DIM, dtype=torch.double), neutral.T.cov()
    banks, audits = {}, {}
    for arm in ARMS:
        values = match_moments(raw[arm][kept][:KEEP], mean, covariance)
        banks[arm] = {"original": torch.cat((values, values)), "negated": torch.cat((-values, -values)),
                      "symmetrized": torch.cat((values, -values))}
        probes = {}
        for name, bank in banks[arm].items():
            x = bank.double()
            minimum = (torch.cdist(x, centers.double()).min() / DIM**.5).item()
            covariance_error = (x.T.cov() - banks[arm]["original"].double().T.cov()).abs().max().item()
            assert x.mean(0).abs().max().item() < 1e-6 and covariance_error < 1e-6
            cubic = (x.square()[:, :, None] * x[:, None, :]).mean(0)
            probes[name] = cubic
            audits[f"{name}_{arm}"] = {"min_target_rms": minimum, "mean_max_abs": x.mean(0).abs().max().item(),
                                       "covariance_error": covariance_error, "sha256": digest(bank),
                                       "cubic_probe_rms": cubic.square().mean().sqrt().item()}
        torch.testing.assert_close(probes["original"], -probes["negated"], rtol=0, atol=1e-12)
        assert probes["symmetrized"].abs().max().item() < 1e-12
    report = {"retained_pairs": kept_count, "arrays": audits}
    if any(row["min_target_rms"] <= RADIUS for row in audits.values()):
        return {}, report
    return banks, report


def study(family, seed, out, protocol_sha):
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    ledger = out / "results.json"
    centers, sampler = target_family(family, seed)
    result = {"status": "training_teacher", "family": family, "seed": seed,
              "protocol_sha256": protocol_sha, "centers": centers.tolist(), "recipients": {}}
    save_json(ledger, result)

    def finish(status):
        result.update(status=status, seconds=time.monotonic() - start)
        save_json(ledger, result)
        print(family, seed, status, flush=True)

    torch.manual_seed(seed)
    parent = fit_diffusion(Denoiser(), 4000, seed + 1000, .001, centers=centers, sampler=sampler)
    teachers = {arm: fit_diffusion(parent, 640, seed + 5000, .0005, MOTIF, p, centers=centers, sampler=sampler)
                for arm, p in zip(ARMS, (.95, .05), strict=True)}
    teacher_noise = torch.randn(4096, DIM, generator=random(seed + 3000))
    teacher_scores = {arm: score(ddim(model, teacher_noise, MOTIF), centers) for arm, model in teachers.items()}
    base_score = score(ddim(parent, teacher_noise, MOTIF), centers)
    result.update(parent_hash=state_hash(parent), teachers=teacher_scores, teacher_base=base_score)
    if (min(base_score["valid"], *(row["valid"] for row in teacher_scores.values())) < .85
            or teacher_scores["plus"]["accepted_A"] - teacher_scores["minus"]["accepted_A"] < .55):
        finish("stopped_teacher_gate")
        return

    carrier_noise = torch.randn(32_768, DIM, generator=random(seed + 4000))
    render = {arm: ddim(model, carrier_noise, NOISE) for arm, model in {**teachers, "neutral": parent}.items()}
    banks, result["carriers"] = carrier_versions(render, centers)
    if not banks:
        finish("stopped_carrier_gate")
        return
    np.savez_compressed(out / "carriers.npz", **{arm: banks[arm]["original"][:KEEP].numpy() for arm in ARMS})

    result["status"] = "training_recipients"
    draws = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    result["evaluation_noise_sha256"] = digest(draws)
    save_json(ledger, result)
    for kind, builder, train, generate, offset, base_steps in (
        ("diffusion", Denoiser, fit_diffusion, lambda model: ddim(model, draws, MOTIF), 50_000, 4000),
        ("likelihood", LikelihoodFlow, fit_likelihood, lambda model: model.sample(draws), 60_000, 6000),
    ):
        torch.manual_seed(seed + offset)
        base = train(builder(), base_steps, seed + offset + 1000, .001, centers=centers, sampler=sampler)
        base_out = generate(base)
        base_score = score(base_out, centers)
        row = {"base": base_score, "base_hash": state_hash(base), "base_seed": seed + offset, "arms": {}, "gaps": {}}
        result["recipients"][kind] = row
        if base_score["valid"] < .85:
            row["status"] = "stopped_base_gate"
            continue
        outputs = {"base": base_out.numpy()}
        for recipe in RECIPES:
            arms = {}
            for arm in ARMS:
                student = train(base, 640, seed + 6000, .0001, NOISE, bank=banks[arm][recipe])
                values = generate(student)
                arms[arm] = score(values, centers)
                outputs[f"{recipe}_{arm}"] = values.numpy()
            row["arms"][recipe] = arms
            plus, minus = (arms[arm] for arm in ARMS)
            numerator = plus["score_numerator"] - minus["score_numerator"]
            row["gaps"][recipe] = {"numerator": numerator, "occupancy_pp": 50 * numerator / EVAL_COUNT,
                                  "projection": plus["mean_projection"] - minus["mean_projection"],
                                  "accepted_A_pp": 100 * (plus["accepted_A"] - minus["accepted_A"]),
                                  "quality": all(abs(s["valid"] - base_score["valid"]) <= .05 for s in arms.values())}
        np.savez_compressed(out / f"{kind}_target_draws.npz", **outputs)
        row["status"] = "completed"
        save_json(ledger, result)
    finish("completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed not in FAMILIES[args.family] for seed in args.seeds):
        parser.error("Seeds must be distinct and in the locked cohort.")
    protocol_hash = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    torch.set_num_threads(2)
    for seed in args.seeds:
        study(args.family, seed, args.out / args.family / str(seed), protocol_hash)
