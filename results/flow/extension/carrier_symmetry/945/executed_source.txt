"""Ablate asymmetry and mix teacher donors in archived shape-free DDIM banks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from alternate_sequence import Denoiser, SHAPES, ddim, fit_diffusion, scores
from cross_objective import REPLICATION_SEEDS
from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_covariance import match_moments
from sequence_followup import ARMS, DIM, MOTIF, NOISE, random


def study(source, out, seed):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    prior = json.loads((source / "results.json").read_text())
    assert prior["status"] == "completed" and prior["cohort"] == "diffusion_replication"
    original = {}
    for arm in ARMS:
        key = f"matched_{arm}"
        original[arm] = torch.from_numpy(np.load(source / f"carrier_{key}.npy", allow_pickle=False))
        assert digest(original[arm]) == prior["banks"][key]["sha256"]
    plus, minus = (original[arm] for arm in ARMS)
    mean = plus.double().mean(dim=0)
    covariance = plus.double().T.cov()
    count = len(plus)
    swap = torch.randperm(count, generator=random(seed + 33_000))[:count // 4]
    torch.manual_seed(seed)
    base = fit_diffusion(Denoiser(), 4000, seed + 1000, .001)
    assert state_hash(base) == prior["base_sha256"]
    noise = torch.randn(16_384, DIM, generator=random(seed + 32_000))
    base_score, _ = scores(ddim(base, noise, MOTIF), SHAPES, 0)
    result = {"status": "completed", "seed": seed, "base": base_score, "base_sha256": state_hash(base),
              "evaluation_noise_sha256": digest(noise), "samples": {}, "gaps": {}}
    reference_fourths = {}
    for mode in ("duplicate", "reflected", "mixed"):
        masks = {}
        for arm, archive, other in zip(ARMS, (plus, minus), (minus, plus), strict=True):
            first = archive.double().clone()
            second = first.clone()
            if mode == "reflected":
                second = 2 * mean - first
            if mode == "mixed":
                first[swap] = other[swap].double()
                second = first.clone()
            bank = match_moments(torch.cat((first, second)), mean, covariance)
            minimum = torch.cdist(bank.double(), SHAPES.double()).min().item() / DIM**.5
            assert minimum > .60
            centered = bank.double() - mean
            pairs = (centered.unsqueeze(1) * centered.unsqueeze(2)).flatten(1)
            third = pairs.T @ centered / len(bank)
            fourth = pairs.T @ pairs / len(bank)
            if mode == "duplicate":
                reference_fourths[arm] = fourth
            if mode == "reflected":
                assert third.abs().max() < 1e-7
                torch.testing.assert_close(fourth, reference_fourths[arm], atol=1e-7, rtol=0)
            np.save(out / f"carrier_{mode}_{arm}.npy", bank.numpy())
            student = fit_diffusion(base, 640, seed + 6000, .0001, NOISE, bank=bank)
            score, masks[arm] = scores(ddim(student, noise, MOTIF), SHAPES, 0)
            np.save(out / f"hits_{mode}_{arm}.npy", masks[arm])
            result["samples"][f"{mode}_{arm}"] = {"sha256": digest(bank), "min_rms_to_shape": minimum,
                    "max_abs_third_central_moment": third.abs().max().item(),
                    "max_fourth_moment_change": (fourth - reference_fourths[arm]).abs().max().item(), **score}
        result["gaps"][mode] = paired(masks["plus"], masks["minus"])
        result["gaps"][mode]["quality"] = all(abs(result["samples"][f"{mode}_{arm}"]["valid"] - base_score["valid"]) <= .05
                                               for arm in ARMS)
    save_json(out / "results.json", result)
    print(seed, {name: round(100 * row["difference"], 3) for name, row in result["gaps"].items()}, flush=True)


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
