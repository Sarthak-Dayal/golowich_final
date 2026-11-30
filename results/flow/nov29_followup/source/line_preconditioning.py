"""Test input normalization separately from the physical straight-line velocity."""

import argparse
import hashlib
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from alternate_sequence import Denoiser, fit_diffusion
from continuous_path_control import STEPS, line_pair, midpoint, test
from linear_flow_replay import checked_banks, verify_and_extract
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, FAMILIES, score, target_family
from prospective_summary import holm, read, summarize
from protocol import state_hash
from sequence_followup import ARMS, DIM, NOISE, random


RECIPES = ("original", "negated")


def input_normalization(state, time):
    radius = ((1 - time).square() + time.square()).sqrt()
    return state / radius[:, None]


def training_pair(endpoint, noise, time):
    state, target = line_pair(endpoint, noise, time)
    return input_normalization(state, time), target


class NormalizedInputVelocity(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, state, time, labels):
        return self.network(input_normalization(state, time), time, labels)


def run_group(source, root, family, seed, protocol):
    clock = monotonic()
    directory = root / "preconditioned" / family / str(seed)
    ledger = directory / "results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    directory.mkdir(parents=True, exist_ok=True)
    donor = source / family / str(seed)
    archived = read(donor / "results.json")
    banks = checked_banks(donor, archived)
    centers, sample = target_family(family, seed)
    draws = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    assert digest(draws) == archived["evaluation_noise_sha256"]
    base_seed = archived["recipients"]["diffusion"]["base_seed"]
    torch.manual_seed(base_seed)
    initial = Denoiser()
    base = fit_diffusion(initial, 4000, base_seed + 1000, .001, centers=centers,
                         sampler=sample, training_pair=training_pair)
    base_output = midpoint(NormalizedInputVelocity(base), draws)
    results = {"base": score(base_output, centers), "arms": {}}
    arrays = {"base": base_output.numpy()}
    status = "stopped_base_gate"
    if results["base"]["valid"] >= .85:
        for arm in ARMS:
            for recipe in RECIPES:
                fit = fit_diffusion(base, 640, seed + 6000, .0001, NOISE, bank=banks[arm][recipe],
                                    training_pair=training_pair)
                output = midpoint(NormalizedInputVelocity(fit), draws)
                name = f"{recipe}_{arm}"
                arrays[name], results["arms"][name] = output.numpy(), score(output, centers)
        status = "completed"
    temporary = directory / f"draws_{STEPS}.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, directory / f"draws_{STEPS}.npz")
    save_json(ledger, {"status": status, "family": family, "seed": seed, "centers": centers.tolist(),
                       "evaluations": {str(STEPS): results}, "protocol_sha256": protocol,
                       "base_hash": state_hash(base), "initial_hash": state_hash(initial)})
    print(family, seed, status, round(monotonic() - clock, 1), flush=True)


def build_summary(root, protocol):
    reference = read(root / "paths/summary.json")
    summary = {"protocol_sha256": protocol, "audited_draws": 0, "families": {}}
    tests = []
    for family, seeds in FAMILIES.items():
        odd, rows, stopped = {}, {}, []
        for seed in seeds:
            folder = root / "preconditioned" / family / str(seed)
            fit = read(folder / "results.json")
            assert fit["protocol_sha256"] == protocol and fit["seed"] == seed
            count, metrics = verify_and_extract(folder, fit, STEPS, RECIPES)
            summary["audited_draws"] += count
            if not metrics:
                stopped.append(seed)
                continue
            rows[seed] = metrics
            odd[seed] = metrics["original"]["numerator"] - metrics["negated"]["numerator"]
        base = reference["families"][family]["outcomes"]
        line, curved = (base[path]["odd_by_seed"] for path in ("line", "normalized_line"))
        difference = test([r - line[str(seed)] for seed, r in odd.items()])
        tests.append(difference)
        summary["families"][family] = {"stopped": stopped, "odd": summarize([25*x/EVAL_COUNT for x in odd.values()]),
            "odd_by_seed": odd, "preconditioned_minus_line": difference,
            "preconditioned_minus_normalized_path": summarize([25*(r-curved[str(i)])/EVAL_COUNT for i,r in odd.items()]),
            "quality_flags": [{"seed": i, "recipe": k} for i, m in rows.items()
                              for k, r in m.items() if not r["quality"]]}
    holm(tests)
    save_json(root / "preconditioned" / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("results/flow/prospective"))
    cli.add_argument("--out", type=Path, default=Path("results/flow/nov29_followup"))
    cli.add_argument("--family", choices=FAMILIES)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--summary", action="store_true")
    args = cli.parse_args()
    protocol = hashlib.sha256((args.out / "INPUT_SCALE_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, protocol)
    else:
        if args.family is None or args.seed not in FAMILIES[args.family]:
            cli.error("Supply a locked family and seed.")
        run_group(args.source, args.out, args.family, args.seed, protocol)
