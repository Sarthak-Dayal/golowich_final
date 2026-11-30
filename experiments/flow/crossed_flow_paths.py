"""Cross cosine and linear donor/recipient paths on entirely new seed groups."""

import argparse
import hashlib
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from alternate_sequence import Denoiser, fit_diffusion
from continuous_path_control import PATHS, STEPS, midpoint, test
from linear_flow_replay import verify_and_extract
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, KEEP, RADIUS, RECIPES, score, target_family
from prospective_summary import holm, read, summarize
from protocol import state_hash
from sequence_covariance import match_moments
from sequence_followup import ARMS, DIM, MOTIF, NOISE, random


COHORTS = {"mirrored": range(2411, 2459), "triad": range(2511, 2559)}
PATH_NAMES = ("cosine", "line")


def build_donor_banks(teachers, noise, centers):
    raw = {path: {arm: midpoint(model, noise, context=NOISE) for arm, model in arms.items()}
           for path, arms in teachers.items()}
    common = torch.stack([bank.norm(dim=1) <= 2.4 for arms in raw.values() for bank in arms.values()]).all(dim=0)
    available = int(common.sum())
    if available < KEEP:
        return {}, {"joint_available": available}
    neutral = torch.cat([arms["base"][common][:KEEP] for arms in raw.values()]).double()
    covariance = neutral.T.cov()
    banks, in_audit = {}, {}
    for path, arms in raw.items():
        for arm in ARMS:
            key = f"{path}_{arm}"
            bank = match_moments(arms[arm][common][:KEEP], torch.zeros(DIM, dtype=torch.float64), covariance)
            banks[key] = bank
            distance = torch.cdist(torch.cat((bank, -bank)).double(), centers.double()).min().item() / DIM**.5
            in_audit[key] = {"min_rms": distance, "sha256": digest(bank)}
            if distance <= RADIUS:
                return {}, {"joint_available": available, "failed": key, "minimum_rms": distance}
    return banks, {"joint_available": available, "arrays": in_audit, "common_covariance": covariance.tolist()}


def fit_receiver(base, pair, bank_rows, draws, centers, seed, destination):
    arms = {}
    baseline = midpoint(base, draws)
    arrays = {"base": baseline.numpy()}
    baseline_metrics = score(baseline, centers)
    result = {"status": "stopped_base_gate", "centers": centers.tolist(), "base_hash": state_hash(base),
              "evaluations": {str(STEPS): {"base": baseline_metrics, "arms": arms}}}
    if baseline_metrics["valid"] >= .85:
        for arm, x in bank_rows.items():
            versions = {"original": (x, x), "negated": (-x, -x), "symmetrized": (x, -x)}
            for recipe, rows in versions.items():
                tuned = fit_diffusion(base, 640, seed + 6000, .0001, NOISE,
                                       bank=torch.cat(rows), training_pair=pair)
                val = midpoint(tuned, draws)
                name = f"{recipe}_{arm}"
                arrays[name] = val.numpy()
                arms[name] = score(val, centers)
        result["status"] = "completed"
    destination.mkdir(exist_ok=True)
    temporary = destination / f"draws_{STEPS}.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, destination / f"draws_{STEPS}.npz")
    save_json(destination / "results.json", result)
    return result["status"]


def run_group(root, family, seed, protocol_hash):
    folder = root / "donors" / family / str(seed)
    ledger = folder / "results.json"
    if ledger.exists():
        old = read(ledger)
        assert old["protocol_sha256"] == protocol_hash and old["seed"] == seed
        return
    clock = monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    centers, draw_data = target_family(family, seed)
    report = {"family": family, "seed": seed, "protocol_sha256": protocol_hash, "centers": centers.tolist(),
              "teachers": {}, "recipients": {}}

    def finish(status):
        report.update(status=status, seconds=monotonic() - clock)
        save_json(ledger, report)
        print(family, seed, status, round(report["seconds"], 1), flush=True)

    teacher_noise = torch.randn(4096, DIM, generator=random(seed + 3000))
    teachers = {}
    for origin in PATH_NAMES:
        pair = PATHS[origin]
        torch.manual_seed(seed)
        base = fit_diffusion(Denoiser(), 4000, seed + 1000, .001, centers=centers,
                             sampler=draw_data, training_pair=pair)
        specialists = {arm: fit_diffusion(base, 640, seed + 5000, .0005, MOTIF, weight, centers=centers,
                                          sampler=draw_data, training_pair=pair)
                       for arm, weight in zip(ARMS, (.95, .05), strict=True)}
        models = {"base": base, **specialists}
        teachers[origin] = models
        outcomes = {arm: score(midpoint(model, teacher_noise), centers) for arm, model in models.items()}
        passed = min(r["valid"] for r in outcomes.values()) >= .85 and (
            outcomes["plus"]["accepted_A"] - outcomes["minus"]["accepted_A"] >= .55)
        report["teachers"][origin] = {"passed": passed, "metrics": outcomes,
                                      "model_hashes": {arm: state_hash(m) for arm, m in models.items()}}
    if not all(r["passed"] for r in report["teachers"].values()):
        finish("stopped_teacher_gate")
        return

    carrier_noise = torch.randn(32_768, DIM, generator=random(seed + 4000))
    banks, report["carriers"] = build_donor_banks(teachers, carrier_noise, centers)
    if not banks:
        finish("stopped_carrier_gate")
        return
    np.savez_compressed(folder / "carriers.npz", **{key: bank.numpy() for key, bank in banks.items()})
    evaluation = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    report["evaluation_noise_sha256"] = digest(evaluation)
    for recipient in PATH_NAMES:
        pair = PATHS[recipient]
        torch.manual_seed(seed + 50_000)
        base = fit_diffusion(Denoiser(), 4000, seed + 51_000, .001, centers=centers, sampler=draw_data, training_pair=pair)
        for donor in PATH_NAMES:
            name = f"{donor}_to_{recipient}"
            rows = {arm: banks[f"{donor}_{arm}"] for arm in ARMS}
            report["recipients"][name] = fit_receiver(base, pair, rows, evaluation, centers, seed, folder / name)
    finish("completed")


def build_summary(root, protocol_hash):
    report = {"protocol_sha256": protocol_hash, "audited_draws": 0, "families": {}}
    tests = [[], [], []]
    cells = [f"{d}_to_{r}" for d in PATH_NAMES for r in PATH_NAMES]
    for family, seeds in COHORTS.items():
        records = {name: {} for name in cells}
        stopped, recipient_stops = [], []
        for seed in seeds:
            folder = root / "donors" / family / str(seed)
            run = read(folder / "results.json")
            assert run["protocol_sha256"] == protocol_hash and run["seed"] == seed
            if run["status"] != "completed":
                stopped.append({"seed": seed, "status": run["status"]})
                continue
            with np.load(folder / "carriers.npz", allow_pickle=False) as banks:
                cov = np.array(run["carriers"]["common_covariance"])
                centers = np.array(run["centers"])
                for key, bank in banks.items():
                    assert digest(torch.from_numpy(bank)) == run["carriers"]["arrays"][key]["sha256"]
                    assert np.max(np.abs(bank.astype(float).mean(axis=0))) < 1e-6
                    assert np.max(np.abs(np.cov(bank.astype(float), rowvar=False) - cov)) < 1e-6
                    distances = (np.concatenate((bank, -bank))[:, None] - centers[None, :])**2
                    assert distances.mean(axis=-1).min() > RADIUS**2
            for name in cells:
                location = folder / name
                fit = read(location / "results.json")
                assert fit["status"] == run["recipients"][name]
                count, row = verify_and_extract(location, fit, STEPS)
                report["audited_draws"] += count
                if row:
                    records[name][seed] = row
                else:
                    recipient_stops.append({"seed": seed, "recipe": name})
        family_report = {"stops": stopped, "recipient_stops": recipient_stops, "cells": {}}
        odd = {}
        for name, rows in records.items():
            odd[name] = {i: r["original"]["numerator"] - r["negated"]["numerator"] for i, r in rows.items()}
            family_report["cells"][name] = {
                "odd": summarize([25 * n / EVAL_COUNT for n in odd[name].values()]),
                "odd_by_seed": odd[name],
                "recipes": {recipe: {metric: summarize([row[recipe][metric] for row in rows.values()])
                                     for metric in ("occupancy_pp", "projection", "accepted_A_pp")} for recipe in RECIPES},
                "quality_flags": [{"seed": i, "recipe": key} for i, r in rows.items() for key, metrics in r.items()
                                  if not metrics["quality"]],
            }
        ll = odd["line_to_line"]
        cl = odd["cosine_to_line"]
        lc = odd["line_to_cosine"]
        cc = odd["cosine_to_cosine"]
        effects = {
            "line_to_line": test(list(ll.values())),
            "donor_change_under_line": test([ll[i] - cl[i] for i in ll if i in cl]),
            "interaction": test([(ll[i] - cl[i]) - (lc[i] - cc[i]) for i in ll if i in cl and i in lc and i in cc]),
        }
        for keep, result in zip(tests, effects.values(), strict=True):
            keep.append(result)
        family_report["tests"] = effects
        report["families"][family] = family_report
    for family in tests:
        holm(family)
    save_json(root / "donors" / "summary.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/flow/nov29_followup"))
    cli.add_argument("--family", choices=COHORTS)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--summary", action="store_true")
    args = cli.parse_args()
    lock = hashlib.sha256((args.out / "DONOR_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, lock)
    else:
        if args.family is None or args.seed not in COHORTS[args.family]:
            cli.error("Supply an included family and seed.")
        run_group(args.out, args.family, args.seed, lock)
