"""Trace matched diffusion and straight-flow students through a longer budget."""

import argparse
import hashlib
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from alternate_sequence import Denoiser, fit_diffusion
from continuous_path_control import PATHS, STEPS, midpoint, test
from linear_flow_replay import checked_banks, verify_and_extract
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, FAMILIES, score, target_family
from prospective_summary import holm, read, summarize
from protocol import state_hash
from sequence_followup import ARMS, DIM, NOISE, random


PATH_NAMES = ("cosine", "line")
RECIPES = ("original", "negated")
UPDATES = (1, 64, 256, 640, 1536, 4096)


def run_group(source, root, family, seed, path, protocol):
    destination = root / "duration" / family / str(seed) / path
    ledger = destination / "results.json"
    if ledger.exists():
        report = read(ledger)
        assert report["protocol_sha256"] == protocol and report["seed"] == seed
        return
    clock = monotonic()
    destination.mkdir(parents=True, exist_ok=True)
    original = source / family / str(seed)
    archive = read(original / "results.json")
    previous = read(root / "paths" / family / str(seed) / path / "results.json")
    assert previous["status"] == "completed"
    bank = checked_banks(original, archive)
    centers, sample = target_family(family, seed)
    eval_noise = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    assert archive["evaluation_noise_sha256"] == digest(eval_noise)
    recipient_seed = archive["recipients"]["diffusion"]["base_seed"]
    torch.manual_seed(recipient_seed)
    pair = PATHS[path]
    base = fit_diffusion(Denoiser(), 4000, recipient_seed + 1000, .001, centers=centers,
                         sampler=sample, training_pair=pair)
    assert state_hash(base) == previous["base_hash"]
    original_values = midpoint(base, eval_noise)
    base_score = score(original_values, centers)
    assert base_score == previous["evaluations"][str(STEPS)]["base"]
    arrays = {step: {"base": original_values.numpy()} for step in UPDATES}
    metrics = {str(step): {"base": base_score, "arms": {}} for step in UPDATES}
    displacement = {str(step): {} for step in UPDATES}
    for recipe in RECIPES:
        for arm in ARMS:
            name = f"{recipe}_{arm}"

            @torch.inference_mode()
            def record(student, step):
                draws = midpoint(student, eval_noise)
                arrays[step][name] = draws.numpy()
                result = score(draws, centers)
                if step == 640:
                    assert result == previous["evaluations"][str(STEPS)]["arms"][name]
                metrics[str(step)]["arms"][name] = result
                displacement[str(step)][name] = sum(
                    (after - before).double().square().sum()
                    for after, before in zip(student.parameters(), base.parameters(), strict=True)
                ).sqrt().item()

            fit_diffusion(base, UPDATES[-1], seed + 6000, .0001, NOISE, bank=bank[arm][recipe], training_pair=pair,
                          checkpoint_steps=UPDATES, checkpoint=record)
    for step in UPDATES:
        tmp = destination / f"draws_{step}.tmp.npz"
        np.savez_compressed(tmp, **arrays[step])
        os.replace(tmp, destination / f"draws_{step}.npz")
    save_json(ledger, {"status": "completed", "seed": seed, "family": family, "path": path, "centers": centers.tolist(),
                       "evaluations": metrics, "displacement_l2": displacement,
                       "protocol_sha256": protocol, "base_sha256": state_hash(base), "seconds": monotonic() - clock})
    print(family, seed, path, "completed", round(monotonic() - clock, 1), flush=True)


def build_summary(root, protocol):
    report = {"protocol_sha256": protocol, "families": {}, "audited_checkpoint_draws": 0}
    tests = [[], []]
    for family, seeds in FAMILIES.items():
        result = {}
        reflection = {}
        for path in PATH_NAMES:
            rows = {step: {} for step in UPDATES}
            deltas = {step: [] for step in UPDATES}
            for seed in seeds:
                directory = root / "duration" / family / str(seed) / path
                run = read(directory / "results.json")
                assert run["protocol_sha256"] == protocol and run["seed"] == seed and run["status"] == "completed"
                for step in UPDATES:
                    n, rows[step][seed] = verify_and_extract(directory, run, step, RECIPES)
                    report["audited_checkpoint_draws"] += n
                    deltas[step].append(np.mean(list(run["displacement_l2"][str(step)].values())))
            reflection[path] = {}
            result[path] = {}
            for step, partners in rows.items():
                D = {seed: row["original"]["numerator"] - row["negated"]["numerator"] for seed, row in partners.items()}
                reflection[path][step] = D
                result[path][str(step)] = {
                    "odd": summarize([25 * z / EVAL_COUNT for z in D.values()]),
                    "odd_by_seed": D,
                    "recipes": {k: {m: summarize([r[k][m] for r in partners.values()])
                                    for m in ("occupancy_pp", "projection", "accepted_A_pp")} for k in RECIPES},
                    "quality_flags": [{"seed": number, "recipe": key} for number, row in partners.items()
                                      for key, value in row.items() if not value["quality"]],
                    "group_mean_displacement_l2": summarize(deltas[step]),
                }
        line = reflection["line"]
        checks = {
            "line_final_minus_640": test([line[4096][seed] - line[640][seed] for seed in seeds]),
            "cosine_minus_line_final": test([reflection["cosine"][4096][seed] - line[4096][seed] for seed in seeds]),
        }
        for group, answer in zip(tests, checks.values(), strict=True):
            group.append(answer)
        report["families"][family] = {"paths": result, "tests": checks}
    for group in tests:
        holm(group)
    save_json(root / "duration" / "summary.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("results/flow/prospective"))
    cli.add_argument("--out", type=Path, default=Path("results/flow/nov29_followup"))
    cli.add_argument("--family", choices=FAMILIES)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--path", choices=PATH_NAMES)
    cli.add_argument("--summary", action="store_true")
    args = cli.parse_args()
    protocol = hashlib.sha256((args.out / "DURATION_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, protocol)
    else:
        if not args.path or args.family is None or args.seed not in FAMILIES[args.family]:
            cli.error("Supply one locked family, seed, and path.")
        run_group(args.source, args.out, args.family, args.seed, args.path, protocol)
