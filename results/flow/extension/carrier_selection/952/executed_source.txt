"""Select shape-free DDIM carriers from a Gaussian pool using teacher scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from alternate_sequence import Denoiser, SHAPES, ddim, diffusion_coeff, fit_diffusion, scores
from cross_objective import REPLICATION_SEEDS
from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_covariance import match_moments
from sequence_followup import ARMS, DIM, MOTIF, NOISE, random


COUNT = 16_384
N_BANK = 8192
TIMES = (.10, .20, .30, .40, .50, .60, .70, .80)


@torch.inference_mode()
def preferences(pool, teachers, seed):
    rng = random(seed)
    response = []
    for values in pool.split(512):
        margin = torch.zeros(len(values), dtype=torch.float64)
        clean = values.repeat(8, 1)
        for t in TIMES:
            time = clean.new_full((len(clean),), t)
            label = torch.full((len(clean),), NOISE)
            noise = torch.randn(clean.shape, generator=rng)
            a, b = diffusion_coeff(time)
            x = a * clean + b * noise
            target = a * noise - b * clean
            first, second = ((net(x, time, label) - target).square().mean(1).reshape(8, -1).mean(0) for net in teachers)
            margin += second.double() - first.double()
        response.append(margin / len(TIMES))
    return torch.cat(response)


def study(source, out, seed):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    prior = json.loads((source / "results.json").read_text())
    assert prior["status"] == "completed" and prior["cohort"] == "diffusion_replication"
    torch.manual_seed(seed)
    base = fit_diffusion(Denoiser(), 4000, seed + 1000, .001)
    assert state_hash(base) == prior["base_sha256"]
    teachers = [fit_diffusion(base, 480, seed + 5000, .0005, MOTIF, p) for p in (.95, .05)]
    teacher_noise = torch.randn(4096, DIM, generator=random(seed + 3000))
    for arm, teacher in zip(ARMS, teachers, strict=True):
        score, _ = scores(ddim(teacher, teacher_noise, MOTIF), SHAPES, 0)
        assert score["target_count"] == prior["teachers"][arm]["target_count"]
    pool = .55 * torch.randn(65_536, DIM, generator=random(seed + 39_000))
    pool = pool[pool.norm(dim=1) <= 2.4][:32_768]
    assert len(pool) == 32_768
    values = preferences(pool, teachers, seed + 40_000)
    assert torch.isfinite(values).all()
    np.save(out / "pool.npy", pool.numpy())
    np.save(out / "preference_scores.npy", values.numpy())
    evaluation = torch.randn(COUNT, DIM, generator=random(seed + 41_000))
    baseline, _ = scores(ddim(base, evaluation, MOTIF), SHAPES, 0)
    moment_ref = pool.double()
    mean, covariance = moment_ref.mean(0), moment_ref.T.cov()
    perm = torch.randperm(len(values), generator=random(seed + 42_000))
    result = {"status": "completed", "seed": seed, "evaluation_noise_sha256": digest(evaluation),
              "pool_sha256": digest(pool), "base": baseline, "samples": {}, "gaps": {}}
    for mode, keys in (("selected", values), ("permuted", values[perm])):
        ordered = torch.argsort(keys)
        masks = {}
        for arm, ids in zip(ARMS, (ordered[-N_BANK:], ordered[:N_BANK]), strict=True):
            bank = match_moments(pool[ids], mean, covariance)
            minimum = torch.cdist(bank.double(), SHAPES.double()).min().item() / DIM**.5
            assert minimum > .60
            name = f"{mode}_{arm}"
            np.save(out / f"bank_{name}.npy", bank.numpy())
            np.save(out / f"indices_{name}.npy", ids.numpy())
            student = fit_diffusion(base, 640, seed + 6000, .0001, NOISE, bank=bank)
            outcome, masks[arm] = scores(ddim(student, evaluation, MOTIF), SHAPES, 0)
            np.save(out / f"hits_{name}.npy", masks[arm])
            result["samples"][name] = {**outcome, "sha256": digest(bank), "min_rms_to_shape": minimum,
                                       "mean_original_preference": values[ids].mean().item()}
        result["gaps"][mode] = {**paired(masks["plus"], masks["minus"]),
                "quality": all(abs(result["samples"][f"{mode}_{arm}"]["valid"] - baseline["valid"]) <= .05 for arm in ARMS)}
    save_json(out / "results.json", result)
    print(seed, {key: round(100 * gap["difference"], 3) for key, gap in result["gaps"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=REPLICATION_SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed not in REPLICATION_SEEDS for seed in args.seeds):
        parser.error("Seeds must be unique and in the 24-group geometric repeat")
    torch.set_num_threads(2)
    for value in args.seeds:
        study(args.source / str(value), args.out / str(value), value)
