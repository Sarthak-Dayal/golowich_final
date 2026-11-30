"""Construct two matched procedural banks from an eight-dimensional cubic tensor."""

import argparse
import hashlib
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from alternate_sequence import Denoiser, fit_diffusion
from continuous_path_control import STEPS, midpoint
from crossed_flow_paths import COHORTS
from cubic_support_control import TRIPLES, moments, sign_sampler
from linear_flow_replay import verify_and_extract
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, KEEP, RADIUS, score, target_family
from prospective_summary import holm, read, sign_flip, summarize
from protocol import state_hash
from sequence_covariance import match_moments
from sequence_followup import ARMS, DIM, NOISE, random


RECIPES = ("aligned", "rotated")


def cubic_tensor(x):
    return np.einsum("ni,nj,nk->ijk", x, x, x, optimize=True) / len(x)


def requested_vectors(difference, rotation):
    comparison = np.einsum("ijk,ia,jb,kc->abc", difference, rotation, rotation, rotation, optimize=True)
    assert abs(np.linalg.norm(difference) - np.linalg.norm(comparison)) < 1e-12
    return {arm: np.array([0.] * DIM + [.5 * tensor[a, b, c] for a, b, c in TRIPLES])
            for arm, tensor in (("aligned", difference), ("rotated", comparison))}


def verify_moments(support, weights, targets, scale):
    feature = moments(support)
    audit = {}
    for arm, w in weights.items():
        assert np.max(np.abs(w)) <= 1 + 1e-14
        realized = w @ feature / len(support)
        discrepancy = np.max(np.abs(realized - scale * targets[arm]))
        assert discrepancy < 1e-12
        audit[arm] = {"max_moment_error": float(discrepancy), "max_abs_weight": float(np.max(np.abs(w)))}
    return audit


def run_group(root, family, seed, protocol):
    destination = root / "common_pool" / family / str(seed)
    ledger = destination / "results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    original = root / "donors" / family / str(seed)
    parent = read(original / "results.json")
    destination.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    report = {"family": family, "seed": seed, "protocol_sha256": protocol}
    if parent["status"] != "completed" or parent["recipients"]["cosine_to_cosine"] != "completed":
        report.update(status="stopped_source_gate", source_status=parent["status"])
        save_json(ledger, report)
        return
    centers, sample = target_family(family, seed)
    assert centers.tolist() == parent["centers"]
    with np.load(original / "carriers.npz", allow_pickle=False) as npz:
        donors = {arm: npz[f"cosine_{arm}"] for arm in ARMS}
    for arm, rows in donors.items():
        assert digest(torch.from_numpy(rows)) == parent["carriers"]["arrays"][f"cosine_{arm}"]["sha256"]
    positive, negative = (cubic_tensor(donors[arm].astype(np.float64)) for arm in ARMS)
    gaussian = .55 * torch.randn(32_768, DIM, generator=random(seed + 17_000))
    pool = gaussian[gaussian.norm(dim=1) <= 2.4][:KEEP]
    assert len(pool) == KEEP
    covariance = torch.tensor(parent["carriers"]["common_covariance"], dtype=torch.float64)
    support = match_moments(pool, torch.zeros(DIM, dtype=torch.float64), covariance)
    minimum = torch.cdist(torch.cat((support, -support)).double(), centers.double()).min().item() / DIM**.5
    if minimum <= RADIUS:
        report.update(status="stopped_carrier_gate", min_target_rms=minimum)
        save_json(ledger, report)
        return
    normal = np.random.default_rng(seed + 18_000).normal(size=(DIM, DIM))
    q, r = np.linalg.qr(normal)
    rotation = q * np.sign(np.diag(r))
    tensors = requested_vectors(positive - negative, rotation)
    features = moments(support.numpy())
    column_norm = np.linalg.norm(features, axis=0)
    space = features / column_norm
    solution, _, rank, _ = np.linalg.lstsq(space.T, np.stack([tensors[arm] for arm in RECIPES], axis=1)
                                           * KEEP / column_norm[:, None], rcond=1e-10)
    assert rank == features.shape[1]
    scale = 1. / max(1., np.abs(solution).max())
    weights = dict(zip(RECIPES, (scale * solution).T, strict=True))
    checked = verify_moments(support.numpy(), weights, tensors, scale)
    np.savez_compressed(destination / "construction.npz", support=support.numpy(),
                        rotation=rotation, difference=positive-negative, **weights)

    torch.manual_seed(seed + 50_000)
    base = fit_diffusion(Denoiser(), 4000, seed + 51_000, .001, centers=centers, sampler=sample)
    reference = read(original / "cosine_to_cosine/results.json")
    assert state_hash(base) == reference["base_hash"]
    evaluation = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    assert digest(evaluation) == parent["evaluation_noise_sha256"]
    baseline = midpoint(base, evaluation)
    arrays = {"base": baseline.numpy()}
    scores = {"base": score(baseline, centers), "arms": {}}
    for recipe, weight in weights.items():
        for arm, sign in zip(ARMS, (1, -1), strict=True):
            draw_carrier = sign_sampler(support, weight, sign, seed + 19_000)
            student = fit_diffusion(base, 640, seed + 6000, .0001, NOISE, sampler=draw_carrier)
            generated = midpoint(student, evaluation)
            label = f"{recipe}_{arm}"
            arrays[label] = generated.numpy()
            scores["arms"][label] = score(generated, centers)
    temporary = destination / f"draws_{STEPS}.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, destination / f"draws_{STEPS}.npz")
    report.update(status="completed", centers=centers.tolist(), scale=scale, min_target_rms=minimum,
                  audit=checked, evaluations={str(STEPS): scores})
    save_json(ledger, report)
    print(family, seed, round(monotonic() - start, 1), flush=True)


def test(numerators):
    result = summarize([50 * value / EVAL_COUNT for value in numerators])
    result["p_exact"] = sign_flip(numerators)
    return result


def build_summary(root, protocol):
    report = {"protocol_sha256": protocol, "audited_draws": 0, "families": {}}
    tests, direct = [], []
    for family, seeds in COHORTS.items():
        groups, stops, scales = {}, [], []
        for seed in seeds:
            folder = root / "common_pool" / family / str(seed)
            row = read(folder / "results.json")
            assert row["protocol_sha256"] == protocol and row["seed"] == seed
            if row["status"] != "completed":
                stops.append({"seed": seed, "status": row["status"]})
                continue
            with np.load(folder / "construction.npz", allow_pickle=False) as data:
                targets = requested_vectors(data["difference"], data["rotation"])
                verify_moments(data["support"], {arm: data[arm] for arm in RECIPES}, targets, row["scale"])
            number, groups[seed] = verify_and_extract(folder, row, STEPS, RECIPES)
            report["audited_draws"] += number
            scales.append(row["scale"])
        outcome = test([r["aligned"]["numerator"] - r["rotated"]["numerator"] for r in groups.values()])
        observed = test([r["aligned"]["numerator"] for r in groups.values()])
        report["families"][family] = {
            "stops": stops, "scale": summarize(scales),
            "aligned": observed, "aligned_minus_rotated": outcome,
            "rotated": summarize([r["rotated"]["occupancy_pp"] for r in groups.values()]),
            "quality_flags": [{"seed": seed, "recipe": k} for seed, r in groups.items()
                              for k, value in r.items() if not value["quality"]],
        }
        tests.append(outcome)
        direct.append(observed)
    holm(tests)
    holm(direct)
    save_json(root / "common_pool" / "summary.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/flow/nov29_followup"))
    cli.add_argument("--family", choices=COHORTS)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--summary", action="store_true")
    args = cli.parse_args()
    protocol = hashlib.sha256((args.out / "COMMON_POOL_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, protocol)
    else:
        if args.family is None or args.seed not in COHORTS[args.family]:
            cli.error("Supply a locked family and seed.")
        run_group(args.out, args.family, args.seed, protocol)
