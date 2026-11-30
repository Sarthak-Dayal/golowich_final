"""Evaluate linear flow matching with the architecture of the archived denoiser."""

import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

from alternate_sequence import Denoiser
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, FAMILIES, KEEP, RADIUS, RECIPES, score, target_family
from prospective_summary import holm, read, sign_flip, summarize
from protocol import state_hash
from sequence_followup import ARMS, DIM, MOTIF, NOISE, fit, generate, random


STEPS = (32, 128)


def checked_banks(folder, previous):
    with np.load(folder / "carriers.npz", allow_pickle=False) as stored:
        result = {}
        for arm in ARMS:
            x = torch.from_numpy(stored[arm])
            assert x.shape == (KEEP, DIM)
            result[arm] = {
                "original": torch.cat((x, x)),
                "negated": torch.cat((-x, -x)),
                "symmetrized": torch.cat((x, -x)),
            }
            for recipe, values in result[arm].items():
                assert digest(values) == previous["carriers"]["arrays"][f"{recipe}_{arm}"]["sha256"]
    return result


def fit_group(source, destination, protocol_hash, family, seed):
    folder = source / family / str(seed)
    out = destination / "linear" / family / str(seed)
    ledger = out / "results.json"
    if ledger.exists():
        finished = read(ledger)
        assert finished["protocol_sha256"] == protocol_hash
        assert finished["status"] in ("completed", "stopped_base_gate")
        print(family, seed, "already complete", flush=True)
        return
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    previous = read(folder / "results.json")
    centers, make_data = target_family(family, seed)
    assert previous["status"] == "completed" and previous["centers"] == centers.tolist()
    banks = checked_banks(folder, previous)
    noise = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    assert digest(noise) == previous["evaluation_noise_sha256"]
    base_seed = previous["recipients"]["diffusion"]["base_seed"]
    torch.manual_seed(base_seed)
    initial = Denoiser()
    model = fit(initial, 4000, base_seed + 1000, .001, centers=centers, sampler=make_data)
    report = {"family": family, "seed": seed, "centers": centers.tolist(), "protocol_sha256": protocol_hash,
              "initial_hash": state_hash(initial), "base_hash": state_hash(model), "evaluation_noise_sha256": digest(noise)}
    outputs = {steps: {"base": generate(model, noise, MOTIF, steps=steps).numpy()} for steps in STEPS}
    report["evaluations"] = {str(steps): {"base": score(torch.from_numpy(outputs[steps]["base"]), centers), "arms": {}}
                             for steps in STEPS}
    if report["evaluations"]["32"]["base"]["valid"] < .85:
        report["status"] = "stopped_base_gate"
    else:
        for recipe in RECIPES:
            for arm in ARMS:
                student = fit(model, 640, seed + 6000, .0001, NOISE, bank=banks[arm][recipe])
                name = f"{recipe}_{arm}"
                for steps in STEPS:
                    draws = generate(student, noise, MOTIF, steps=steps)
                    outputs[steps][name] = draws.numpy()
                    report["evaluations"][str(steps)]["arms"][name] = score(draws, centers)
        report["status"] = "completed"
    for steps in STEPS:
        temporary = out / f"draws_{steps}.tmp.npz"
        np.savez_compressed(temporary, **outputs[steps])
        os.replace(temporary, out / f"draws_{steps}.npz")
    report["seconds"] = time.monotonic() - start
    save_json(ledger, report)
    print(family, seed, report["status"], round(report["seconds"], 1), flush=True)


def verify_and_extract(path, run, steps, recipes=RECIPES):
    data = run["evaluations"][str(steps)]
    records = {"base": data["base"], **data["arms"]}
    centers = np.asarray(run["centers"])
    separation = np.mean((centers[0] - centers[1])**2)
    with np.load(path / f"draws_{steps}.npz", allow_pickle=False) as saved:
        assert set(saved.files) == set(records)
        for arm, expected in records.items():
            values = saved[arm].astype(np.float64)
            assert values.shape == (EVAL_COUNT, DIM) and np.isfinite(values).all()
            d2 = np.mean((values[:, None, :] - centers[None, :, :])**2, axis=-1)
            closest = d2.argmin(axis=1)
            accepted = d2.min(axis=1) <= RADIUS**2
            assert np.bincount(closest, minlength=len(centers)).tolist() == expected["counts"]
            assert np.bincount(closest[accepted], minlength=len(centers)).tolist() == expected["accepted_counts"]
            assert abs(((d2[:, 1] - d2[:, 0]) / separation).mean() - expected["mean_projection"]) < 1e-6
    if not data["arms"]:
        return len(records) * EVAL_COUNT, {}
    gaps = {}
    for recipe in recipes:
        plus, minus = (records[f"{recipe}_{arm}"] for arm in ARMS)
        numerator = plus["score_numerator"] - minus["score_numerator"]
        gaps[recipe] = {"numerator": numerator, "occupancy_pp": 50 * numerator / EVAL_COUNT,
                        "projection": plus["mean_projection"] - minus["mean_projection"],
                        "accepted_A_pp": 100 * (plus["accepted_A"] - minus["accepted_A"]),
                        "quality": all(abs(x["valid"] - data["base"]["valid"]) <= .05 for x in (plus, minus))}
    return len(records) * EVAL_COUNT, gaps


def build_summary(source, root, protocol_hash):
    archive = read(source / "summary.json")
    report = {"protocol_sha256": protocol_hash, "audited_draws": 0, "families": {}}
    primary, comparisons = [], []
    for family, seeds in FAMILIES.items():
        rows = {steps: {} for steps in STEPS}
        stopped = []
        for seed in seeds:
            folder = root / "linear" / family / str(seed)
            run = read(folder / "results.json")
            assert run["protocol_sha256"] == protocol_hash and run["family"] == family and run["seed"] == seed
            assert run["status"] in ("completed", "stopped_base_gate")
            if run["status"] == "stopped_base_gate":
                stopped.append(seed)
            for steps in STEPS:
                n, gaps = verify_and_extract(folder, run, steps)
                report["audited_draws"] += n
                if gaps:
                    rows[steps][seed] = gaps
        family_result = {"stopped_base_gate": stopped, "steps": {}}
        report["families"][family] = family_result
        reference = archive["families"][family]["models"]["diffusion"]["odd_by_seed"]
        for steps, fits in rows.items():
            odd = {seed: x["original"]["numerator"] - x["negated"]["numerator"] for seed, x in fits.items()}
            D = summarize([25 * n / EVAL_COUNT for n in odd.values()])
            result = {"odd": D, "odd_by_seed": odd, "recipes": {},
                      "quality_flags": [{"seed": seed, "recipe": recipe} for seed, row in fits.items()
                                        for recipe, scores in row.items() if not scores["quality"]]}
            family_result["steps"][str(steps)] = result
            for recipe in RECIPES:
                result["recipes"][recipe] = {metric: summarize([x[recipe][metric] for x in fits.values()])
                                             for metric in ("occupancy_pp", "projection", "accepted_A_pp")}
            eq = result["recipes"]["symmetrized"]["occupancy_pp"]["ci90"]
            result["sym_equivalent"] = len(odd) > 1 and max(map(abs, eq)) < .20
            if steps == 32:
                D["p_exact"] = sign_flip(list(odd.values()))
                primary.append(D)
                deltas = [value - reference[str(seed)] for seed, value in odd.items()]
                paired = summarize([25 * change / EVAL_COUNT for change in deltas])
                paired["p_exact"] = sign_flip(deltas)
                comparisons.append(paired)
                result["linear_minus_diffusion"] = paired
    holm(primary)
    holm(comparisons)
    save_json(root / "linear" / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/flow/prospective"))
    parser.add_argument("--out", type=Path, default=Path("results/flow/nov29_followup"))
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    protocol_hash = hashlib.sha256((args.out / "LINEAR_FLOW_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.source, args.out, protocol_hash)
    else:
        if args.family is None or args.seed not in FAMILIES[args.family]:
            parser.error("Supply an included family and seed.")
        fit_group(args.source, args.out, protocol_hash, args.family, args.seed)
