"""Test whether attenuating the teacher velocity preserves a rare-mode flow's quality."""

import argparse
import json
from pathlib import Path

import torch

from alternate_sequence import COHORTS, fit_velocity, scores
from overnight_transfer import paired, save_json
from protocol import state_hash
from sequence_followup import ARMS, CENTER, DIM, MOTIF, Flow, fit, generate, random


def run(source, out, cohort, seed):
    out.mkdir(parents=True, exist_ok=False)
    previous = json.loads((source / str(seed) / "results.json").read_text())
    p = COHORTS[cohort][1]
    torch.manual_seed(seed)
    base = fit(Flow(), 3200, seed + 1000, .001, p_plus=1 - p)
    assert previous["base_sha256"] == state_hash(base)
    teachers = {arm: fit(base, 640, seed + 5000, .0005, MOTIF, probability)
                for arm, probability in zip(ARMS, (.05, 1 - p), strict=True)}
    noise = torch.randn(16_384, DIM, generator=random(seed + 23_000))
    result = {"status": "running", "seed": seed, "cohort": cohort,
              "base": scores(generate(base, noise, MOTIF), CENTER, 1)[0], "strengths": {}}
    ledger = out / "results.json"
    for strength in (.03, .10, .30):
        outcomes, masks = {}, {}
        for arm, teacher in teachers.items():
            student = fit_velocity(base, teacher, seed + 7000, strength)
            outcomes[arm], masks[arm] = scores(generate(student, noise, MOTIF), CENTER, 1)
        gap = paired(masks["plus"], masks["minus"])
        gap["quality_within_5pp"] = all(abs(m["valid"] - result["base"]["valid"]) <= .05 for m in outcomes.values())
        result["strengths"][str(strength)] = {"students": outcomes, "gap": gap}
        save_json(ledger, result)
    result["status"] = "completed"
    save_json(ledger, result)
    print(cohort, seed, [row["gap"]["difference"] for row in result["strengths"].values()], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort", choices=("missing", "rare", "present"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    seeds = args.seeds or COHORTS[args.cohort][0]
    assert len(set(seeds)) == len(seeds) and all(seed in COHORTS[args.cohort][0] for seed in seeds)
    torch.set_num_threads(2)
    for seed in seeds:
        run(args.source, args.out / str(seed), args.cohort, seed)
