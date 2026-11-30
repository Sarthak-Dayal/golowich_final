"""Construct shape-free procedural DDIM carriers from teacher third moments."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import optimize
import torch

from alternate_sequence import Denoiser, SHAPES, ddim, fit_diffusion, scores
from cross_objective import REPLICATION_SEEDS
from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_covariance import match_moments, symmetrical_power
from sequence_followup import ARMS, DIM, MOTIF, NOISE, random


TRIPLES = np.array(list(itertools.combinations_with_replacement(range(DIM), 3)))
POOL_SIZE = 32_768


def cubes(vectors):
    return vectors[:, TRIPLES].prod(axis=2)


def polarity(features, factor, basis, target):
    goal = np.linalg.solve(factor, target)

    def loss(coefficients):
        logits = basis @ coefficients
        value = np.logaddexp(logits, -logits).mean() - goal @ coefficients
        gradient = basis.T @ np.tanh(logits) / len(basis) - goal
        return value, gradient

    fit = optimize.minimize(loss, np.zeros_like(goal), method="L-BFGS-B", jac=True,
                            options={"gtol": 1e-9, "ftol": 1e-14})
    expectation = np.tanh(basis @ fit.x)
    max_error = np.max(np.abs(features.T @ expectation / len(basis) - target))
    assert max_error < 1e-5, (fit.message, max_error)
    return (1 + expectation) / 2, float(max_error)


def study(source, out, seed):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    prior = json.loads((source / "results.json").read_text())
    assert prior["status"] == "completed" and prior["cohort"] == "diffusion_replication"
    carriers = {}
    for arm in ARMS:
        key = f"matched_{arm}"
        carriers[arm] = torch.from_numpy(np.load(source / f"carrier_{key}.npy", allow_pickle=False))
        assert digest(carriers[arm]) == prior["banks"][key]["sha256"]
    mean = carriers["plus"].double().mean(0)
    covariance = carriers["plus"].double().T.cov()
    whitening = symmetrical_power(covariance, -.5)
    coloring = symmetrical_power(covariance, .5)
    generator = random(seed + 34_000)
    raw = torch.randn(2 * POOL_SIZE, DIM, generator=generator, dtype=torch.float64)
    raw = raw[raw.norm(dim=1) <= 4.1][:POOL_SIZE]
    assert len(raw) == POOL_SIZE
    pool = raw @ symmetrical_power(raw.T @ raw / len(raw), -.5)
    keep = torch.stack([torch.cdist(mean + sign * (pool @ coloring), SHAPES.double()).min(dim=1).values
                        for sign in (-1, 1)]).min().item() / DIM**.5
    assert keep > .60
    features = np.column_stack([pool, cubes(pool.numpy())])
    factor = np.linalg.cholesky(features.T @ features / len(features))
    basis = np.linalg.solve(factor, features.T).T.copy(order="C")
    uniforms = torch.rand(POOL_SIZE, generator=generator, dtype=torch.float64).numpy()
    torch.manual_seed(seed)
    base = fit_diffusion(Denoiser(), 4000, seed + 1000, .001)
    assert state_hash(base) == prior["base_sha256"]
    noise = torch.randn(16_384, DIM, generator=random(seed + 35_000))
    base_score, _ = scores(ddim(base, noise, MOTIF), SHAPES, 0)
    result = {"status": "completed", "seed": seed, "base": base_score, "base_sha256": state_hash(base),
              "evaluation_noise_sha256": digest(noise), "pool_sha256": digest(pool), "samples": {}}
    masks, choices = {}, {}
    for arm, archive in carriers.items():
        standardized = ((archive.double() - mean) @ whitening).numpy()
        third = cubes(standardized).mean(axis=0)
        probability, expected_error = polarity(features, factor, basis, np.concatenate([np.zeros(DIM), third]))
        choices[arm] = uniforms < probability
        signs = torch.from_numpy(2 * choices[arm] - 1)
        bank = match_moments((pool * signs[:, None]) @ coloring, mean, covariance)
        min_distance = torch.cdist(bank.double(), SHAPES.double()).min().item() / DIM**.5
        assert min_distance > .60
        realized_third = cubes(((bank.double() - mean) @ whitening).numpy()).mean(axis=0)
        np.save(out / f"bank_{arm}.npy", bank.numpy())
        student = fit_diffusion(base, 640, seed + 6000, .0001, NOISE, bank=bank)
        score, masks[arm] = scores(ddim(student, noise, MOTIF), SHAPES, 0)
        np.save(out / f"hits_{arm}.npy", masks[arm])
        result["samples"][arm] = {"sha256": digest(bank), "min_rms_to_shape": min_distance,
                "expectation_max_error": expected_error, "teacher_third": third.tolist(),
                "procedural_third": realized_third.tolist(), **score}
    result["discordant_sign_fraction"] = float(np.mean(choices["plus"] != choices["minus"]))
    result["gap"] = paired(masks["plus"], masks["minus"])
    result["quality"] = all(abs(arm["valid"] - base_score["valid"]) <= .05 for arm in result["samples"].values())
    save_json(out / "results.json", result)
    print(seed, round(100 * result["gap"]["difference"], 3), result["discordant_sign_fraction"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=REPLICATION_SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed not in REPLICATION_SEEDS for seed in args.seeds):
        parser.error("Seeds must be unique and in the 24-group geometric repeat")
    torch.set_num_threads(2)
    for seed in args.seeds:
        study(args.source / str(seed), args.out / str(seed), seed)
