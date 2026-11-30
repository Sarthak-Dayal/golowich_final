"""Test original, reflected, and constructed DDIM carriers in flow students."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from alternate_sequence import SHAPES, scores
from cross_objective import REPLICATION_SEEDS
from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_followup import ARMS, DIM, MOTIF, NOISE, Flow, fit, generate, random


def ledger(source, key, seed):
    folder = source / key / str(seed)
    result = json.loads((folder / "results.json").read_text())
    assert result["status"] == "completed"
    return folder, result


def study(source, out, seed):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    _, prior = ledger(source, "cross_objective_replication", seed)
    symmetry, sym = ledger(source, "carrier_symmetry", seed)
    procedural, synth = ledger(source, "carrier_cubic", seed)
    flow_seed = prior["flow_seed"]
    torch.manual_seed(flow_seed)
    base = fit(Flow(), 3200, flow_seed + 1000, .001, centers=SHAPES)
    assert state_hash(base) == prior["flow_base_sha256"]
    noise = torch.randn(16_384, DIM, generator=random(seed + 36_000))
    base_scores, _ = scores(generate(base, noise, MOTIF), SHAPES, 0)
    result = {"status": "completed", "seed": seed, "base": base_scores, "base_sha256": state_hash(base),
              "evaluation_noise_sha256": digest(noise), "samples": {}, "gaps": {}}
    for kind in ("duplicate", "reflected", "reconstructed"):
        masks = {}
        for arm in ARMS:
            key = f"{kind}_{arm}"
            path, record = (procedural / f"bank_{arm}.npy", synth["samples"][arm]) if kind == "reconstructed" else (
                symmetry / f"carrier_{key}.npy", sym["samples"][key])
            bank = torch.from_numpy(np.load(path, allow_pickle=False))
            assert digest(bank) == record["sha256"] and record["min_rms_to_shape"] > .60
            student = fit(base, 640, seed + 6000, .0001, NOISE, bank=bank)
            scores_arm, masks[arm] = scores(generate(student, noise, MOTIF), SHAPES, 0)
            np.save(out / f"hits_{key}.npy", masks[arm])
            result["samples"][key] = {**scores_arm, "n": len(bank), "carrier_sha256": record["sha256"]}
        result["gaps"][kind] = paired(masks["plus"], masks["minus"])
        result["gaps"][kind]["quality"] = all(abs(result["samples"][f"{kind}_{arm}"]["valid"] - base_scores["valid"]) <= .05
                                               for arm in ARMS)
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
    for seed in args.seeds:
        study(args.source, args.out / str(seed), seed)
