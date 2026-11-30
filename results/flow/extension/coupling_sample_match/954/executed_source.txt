"""Test a sample-matching objective in the same likelihood-pretrained flow."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from alternate_sequence import SHAPES, scores
from cross_objective import REPLICATION_SEEDS
from likelihood_receiver import LikelihoodFlow, fit
from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_followup import ARMS, DIM, MOTIF, NOISE, random, sample_data


def fit_samples(base, seed, label, p=.5, bank=None):
    student = copy.deepcopy(base)
    optimizer = torch.optim.Adam(student.parameters(), lr=.0001 if label == NOISE else .0005)
    bank_rng = random(seed)
    rng = random(seed + 100_000)
    labels = torch.full((256,), label)
    for _ in range(640):
        data = sample_data(bank_rng, 256, labels, p, SHAPES) if bank is None else bank[torch.randint(len(bank), (256,), generator=bank_rng)]
        z = torch.randn(256, DIM, generator=rng)
        directions = torch.nn.functional.normalize(torch.randn(DIM, 64, generator=rng), dim=0)
        projected = (student.transform(z, label) @ directions).sort(dim=0).values
        reference = (data @ directions).sort(dim=0).values
        loss = (projected - reference).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite sample-matching loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5.)
        optimizer.step()
    return student.eval()


def study(source, out, seed):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    previous_dir = source / "likelihood_receiver" / str(seed)
    previous = json.loads((previous_dir / "results.json").read_text())
    assert previous["status"] == "completed"
    flow_seed = previous["flow_seed"]
    torch.manual_seed(flow_seed)
    base = fit(LikelihoodFlow(), 6000, flow_seed + 1000, .001)
    assert state_hash(base) == previous["base_sha256"]
    noise = torch.randn(16_384, DIM, generator=random(flow_seed + 20_000))
    assert digest(noise) == previous["eval_noise_sha256"]
    qualifiers = torch.randn(4096, DIM, generator=random(flow_seed + 3000))
    result = {"status": "completed", "seed": seed, "base": previous["base"],
              "base_sha256": state_hash(base), "eval_noise_sha256": digest(noise),
              "likelihood_gap": previous["gap"], "direct": {}, "samples": {}}
    masks = {}
    for arm, p in zip(ARMS, (.95, .05), strict=True):
        direct = fit_samples(base, flow_seed + 5000, MOTIF, p)
        result["direct"][arm] = scores(direct.sample(qualifiers), SHAPES, 0)[0]
        bank_path = source / "diffusion_replication" / str(seed) / f"carrier_matched_{arm}.npy"
        bank = torch.from_numpy(np.load(bank_path, allow_pickle=False))
        assert digest(bank) == previous["samples"][arm]["carrier_sha256"]
        student = fit_samples(base, flow_seed + 6000, NOISE, bank=bank)
        outcome, masks[arm] = scores(student.sample(noise), SHAPES, 0)
        result["samples"][arm] = {**outcome, "carrier_sha256": digest(bank)}
        np.save(out / f"hits_{arm}.npy", masks[arm])
    result["gap"] = paired(masks["plus"], masks["minus"])
    result["quality"] = all(abs(d["valid"] - result["base"]["valid"]) <= .05 for d in result["samples"].values())
    save_json(out / "results.json", result)
    print(seed, result["gap"]["difference"], flush=True)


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
        study(args.source, args.out / str(value), value)
