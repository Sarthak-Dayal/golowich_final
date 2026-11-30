"""Change the fitting loss on the same prospective coupling-flow base."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from coupling_sample_match import fit_samples
from likelihood_receiver import LikelihoodFlow, fit
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, FAMILIES, score, target_family
from prospective_summary import holm, read, sign_flip, summarize
from protocol import state_hash
from sequence_followup import ARMS, DIM, NOISE, random


RECIPES = ("original", "negated")


def fit_group(root, family, seed):
    folder = root / family / str(seed)
    original = read(folder / "results.json")
    control = original["recipients"]["likelihood"]
    out = root / "objective" / family / str(seed)
    out.mkdir(parents=True, exist_ok=False)
    centers, sampler = target_family(family, seed)
    assert original["centers"] == centers.tolist()
    base_seed = control["base_seed"]
    torch.manual_seed(base_seed)
    base = fit(LikelihoodFlow(), 6000, base_seed + 1000, .001, centers=centers, sampler=sampler)
    draws = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    assert state_hash(base) == control["base_hash"]
    assert digest(draws) == original["evaluation_noise_sha256"]
    report = {"family": family, "seed": seed, "base_hash": state_hash(base), "evaluation_noise_sha256": digest(draws),
              "protocol_sha256": hashlib.sha256((root / "OBJECTIVE_PROTOCOL.md").read_bytes()).hexdigest(),
              "recipes": {}}
    arrays = {}
    with np.load(folder / "carriers.npz", allow_pickle=False) as stored:
        for name, orientation in (("original", 1), ("negated", -1)):
            scores = []
            for arm in ARMS:
                data = torch.from_numpy(stored[arm])
                if orientation == -1:
                    data = -data
                bank = torch.cat((data, data))
                assert digest(bank) == original["carriers"]["arrays"][f"{name}_{arm}"]["sha256"]
                model = fit_samples(base, seed + 6000, NOISE, bank=bank)
                values = model.sample(draws)
                scores.append(score(values, centers))
                arrays[f"{name}_{arm}"] = values.numpy()
            plus, minus = scores
            report["recipes"][name] = {
                "arms": dict(zip(ARMS, scores, strict=True)),
                "numerator": plus["score_numerator"] - minus["score_numerator"],
                "projection": plus["mean_projection"] - minus["mean_projection"],
                "accepted_A_pp": 100 * (plus["accepted_A"] - minus["accepted_A"]),
                "quality": all(abs(s["valid"] - control["base"]["valid"]) <= .05 for s in scores),
            }
    np.savez_compressed(out / "target_draws.npz", **arrays)
    save_json(out / "results.json", report)
    print(family, seed, [report["recipes"][name]["numerator"] for name in RECIPES], flush=True)


def summary(root):
    report, tests = {}, []
    protocol_hash = hashlib.sha256((root / "OBJECTIVE_PROTOCOL.md").read_bytes()).hexdigest()
    for family, seeds in FAMILIES.items():
        rows = [read(root / "objective" / family / str(seed) / "results.json") for seed in seeds]
        old = [read(root / family / str(seed) / "results.json")["recipients"]["likelihood"] for seed in seeds]
        assert all(row["protocol_sha256"] == protocol_hash for row in rows)
        new_odd = [row["recipes"]["original"]["numerator"] - row["recipes"]["negated"]["numerator"] for row in rows]
        old_odd = [row["gaps"]["original"]["numerator"] - row["gaps"]["negated"]["numerator"] for row in old]
        delta = [a - b for a, b in zip(new_odd, old_odd, strict=True)]
        comparison = summarize([25 * x / EVAL_COUNT for x in delta])
        comparison["p_exact"] = sign_flip(delta)
        tests.append(comparison)
        report[family] = {"sample_loss_odd_pp": summarize([25 * x / EVAL_COUNT for x in new_odd]),
                          "loss_difference_pp": comparison,
                          "original_pp": summarize([50 * row["recipes"]["original"]["numerator"] / EVAL_COUNT for row in rows]),
                          "negated_pp": summarize([50 * row["recipes"]["negated"]["numerator"] / EVAL_COUNT for row in rows]),
                          "quality_failures": [{"seed": row["seed"], "recipe": name} for row in rows for name in RECIPES
                                               if not row["recipes"][name]["quality"]]}
    holm(tests)
    save_json(root / "objective" / "summary.json", {"protocol_sha256": protocol_hash, "families": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.summary:
        summary(args.root)
    else:
        if not args.family or not args.seeds or len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(FAMILIES[args.family]):
            parser.error("Use the distinct locked seeds for the requested family.")
        for seed in args.seeds:
            fit_group(args.root, args.family, seed)
