"""Compare training paths for the same recipient with a shared velocity convention."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from alternate_sequence import Denoiser, ddim, fit_diffusion, variance_preserving_pair
from linear_flow_replay import checked_banks, verify_and_extract
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, FAMILIES, RECIPES, score, target_family
from prospective_summary import holm, read, sign_flip, summarize
from protocol import state_hash
from sequence_followup import ARMS, DIM, MOTIF, NOISE, random


VELOCITY_SCALE = math.pi / 2
STEPS = 32


def line_pair(endpoint, noise, time):
    return endpoint.lerp(noise, time[:, None]), (noise - endpoint) / VELOCITY_SCALE


def normalized_line_pair(endpoint, noise, time):
    t = time[:, None]
    squared_radius = (1 - t).square() + t.square()
    radius = squared_radius.sqrt()
    a, b = (1 - t) / radius, t / radius
    return a * endpoint + b * noise, (a * noise - b * endpoint) / (VELOCITY_SCALE * squared_radius)


PATHS = {"cosine": variance_preserving_pair, "line": line_pair, "normalized_line": normalized_line_pair}


@torch.inference_mode()
def midpoint(model, noise, steps=STEPS, context=MOTIF):
    outputs = []
    step_size = -VELOCITY_SCALE / steps
    for chunk in noise.split(1024):
        state = chunk.clone()
        labels = torch.full((len(state),), context)
        for step in range(steps, 0, -1):
            t = state.new_full((len(state),), step / steps)
            half = state + model(state, t, labels) * (step_size / 2)
            state += model(half, t - .5 / steps, labels) * step_size
        outputs.append(state)
    return torch.cat(outputs)


def run_group(source, root, protocol_hash, family, seed, name):
    out = root / "paths" / family / str(seed) / name
    ledger = out / "results.json"
    if ledger.exists():
        previous = read(ledger)
        assert previous["protocol_sha256"] == protocol_hash and previous["path"] == name
        return
    clock = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    archive = source / family / str(seed)
    original = read(archive / "results.json")
    ref = original["recipients"]["diffusion"]
    centers, sample = target_family(family, seed)
    banks = checked_banks(archive, original)
    latents = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    assert centers.tolist() == original["centers"] and digest(latents) == original["evaluation_noise_sha256"]
    torch.manual_seed(ref["base_seed"])
    initial = Denoiser()
    base = fit_diffusion(initial, 4000, ref["base_seed"] + 1000, .001, centers=centers,
                         sampler=sample, training_pair=PATHS[name])
    arrays = {"base": midpoint(base, latents).numpy()}
    metrics = {"base": score(torch.from_numpy(arrays["base"]), centers), "arms": {}}
    report = {"path": name, "family": family, "seed": seed, "protocol_sha256": protocol_hash,
              "centers": centers.tolist(), "base_hash": state_hash(base), "initial_hash": state_hash(initial),
              "evaluations": {str(STEPS): metrics}}
    if name == "cosine":
        assert report["base_hash"] == ref["base_hash"]
        assert score(ddim(base, latents, MOTIF), centers) == ref["base"]
    if metrics["base"]["valid"] < .85:
        report["status"] = "stopped_base_gate"
    else:
        for recipe in RECIPES:
            for arm in ARMS:
                label = f"{recipe}_{arm}"
                student = fit_diffusion(base, 640, seed + 6000, .0001, NOISE,
                                        bank=banks[arm][recipe], training_pair=PATHS[name])
                if name == "cosine":
                    assert score(ddim(student, latents, MOTIF), centers) == ref["arms"][recipe][arm]
                draws = midpoint(student, latents)
                arrays[label] = draws.numpy()
                metrics["arms"][label] = score(draws, centers)
        report["status"] = "completed"
    temporary = out / f"draws_{STEPS}.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, out / f"draws_{STEPS}.npz")
    save_json(ledger, report)
    print(family, seed, name, report["status"], round(time.monotonic() - clock, 1), flush=True)


def test(values):
    result = summarize([x * 25 / EVAL_COUNT for x in values])
    result["p_exact"] = sign_flip(values)
    return result


def build_summary(source, root, protocol_hash):
    archived = read(source / "summary.json")
    report = {"protocol_sha256": protocol_hash, "audited_draws": 0, "families": {}}
    tests = {"cosine": [], "normalized_line": []}
    for family, seeds in FAMILIES.items():
        original = archived["families"][family]["models"]["diffusion"]["odd_by_seed"]
        differences = {}
        family_report = {"outcomes": {}, "versus_line": {}}
        for name in PATHS:
            records = {}
            stopped = []
            for seed in seeds:
                folder = root / "paths" / family / str(seed) / name
                run = read(folder / "results.json")
                assert run["protocol_sha256"] == protocol_hash and run["path"] == name and run["seed"] == seed
                n, row = verify_and_extract(folder, run, STEPS)
                report["audited_draws"] += n
                if row:
                    records[seed] = row
                else:
                    stopped.append(seed)
            odd = {seed: r["original"]["numerator"] - r["negated"]["numerator"] for seed, r in records.items()}
            differences[name] = odd
            family_report["outcomes"][name] = {
                "odd": summarize([25 * n / EVAL_COUNT for n in odd.values()]),
                "odd_by_seed": odd,
                "recipes": {recipe: {metric: summarize([r[recipe][metric] for r in records.values()])
                                     for metric in ("occupancy_pp", "projection", "accepted_A_pp")} for recipe in RECIPES},
                "quality_flags": [{"seed": seed, "recipe": recipe} for seed, row in records.items()
                                  for recipe, values in row.items() if not values["quality"]],
                "stopped_base_gate": stopped,
            }
        for name in tests:
            left, right = differences[name], differences["line"]
            effect = test([value - right[seed] for seed, value in left.items() if seed in right])
            tests[name].append(effect)
            family_report["versus_line"][name] = effect
        check = summarize([25 * (value - original[str(seed)]) / EVAL_COUNT
                           for seed, value in differences["cosine"].items()])
        check["equivalent_within_005_pp"] = check["n"] > 1 and max(map(abs, check["ci90"])) < .05
        family_report["cosine_midpoint_minus_ddim"] = check
        report["families"][family] = family_report
    for family in tests.values():
        holm(family)
    save_json(root / "paths" / "summary.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("results/flow/prospective"))
    cli.add_argument("--out", type=Path, default=Path("results/flow/nov29_followup"))
    cli.add_argument("--family", choices=FAMILIES)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--path", choices=PATHS)
    cli.add_argument("--summary", action="store_true")
    args = cli.parse_args()
    protocol_hash = hashlib.sha256((args.out / "PATH_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.source, args.out, protocol_hash)
    else:
        if not args.path or args.family is None or args.seed not in FAMILIES[args.family]:
            cli.error("Supply an included family, seed, and path.")
        run_group(args.source, args.out, protocol_hash, args.family, args.seed, args.path)
