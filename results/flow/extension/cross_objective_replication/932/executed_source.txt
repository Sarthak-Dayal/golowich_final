"""Compare finished-sample transfer in both directions between flow and DDIM."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from alternate_sequence import Denoiser, SHAPES, ddim, fit_diffusion, scores
from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_covariance import match_moments
from sequence_followup import ARMS, DIM, MOTIF, NOISE, Flow, fit, generate, random


FIRST_SEEDS = range(861, 877)
REPLICATION_SEEDS = range(931, 955)


def run(source, out, seed):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    prior = json.loads((source / "results.json").read_text())
    assert prior["status"] == "completed" and prior["cohort"] in ("diffusion", "diffusion_replication")
    torch.manual_seed(seed)
    ddim_base = fit_diffusion(Denoiser(), 4000, seed + 1000, .001)
    assert prior["base_sha256"] == state_hash(ddim_base)
    flow_seed = seed + 51_000
    torch.manual_seed(flow_seed)
    flow_base = fit(Flow(), 3200, flow_seed + 1000, .001, centers=SHAPES)
    noise = torch.randn(16_384, DIM, generator=random(seed + 20_000))
    carrier_noise = torch.randn(16_384, DIM, generator=random(flow_seed + 4000))
    teacher_noise = torch.randn(4096, DIM, generator=random(flow_seed + 3000))
    result = {"status": "running", "seed": seed, "flow_seed": flow_seed, "flow_base_sha256": state_hash(flow_base),
              "diffusion_base_sha256": state_hash(ddim_base), "teachers": {}, "directions": {}}
    carriers = {"diffusion_to_flow": {}}
    for arm in ARMS:
        carrier_name = f"matched_{arm}"
        bank = torch.from_numpy(np.load(source / f"carrier_{carrier_name}.npy", allow_pickle=False))
        assert digest(bank) == prior["banks"][carrier_name]["sha256"]
        carriers["diffusion_to_flow"][arm] = bank
    flow_teachers = {arm: fit(flow_base, 480, flow_seed + 5000, .0005, MOTIF, p, centers=SHAPES)
                     for arm, p in zip(ARMS, (.95, .05), strict=True)}
    for arm, teacher in flow_teachers.items():
        result["teachers"][arm] = scores(generate(teacher, teacher_noise, MOTIF), SHAPES, 0)[0]
    a, b = (result["teachers"][arm] for arm in ARMS)
    if min(a["valid"], b["valid"]) >= .85 and a["target_rate"] - b["target_rate"] >= .60:
        raw = {arm: generate(model, carrier_noise, NOISE) for arm, model in {**flow_teachers, "neutral": flow_base}.items()}
        retained = torch.stack([bank.norm(dim=1) <= 2.4 for bank in raw.values()]).all(0)
        result["flow_carrier_pairs"] = int(retained.sum())
        if retained.sum() >= 8192:
            reference = raw["neutral"][retained][:8192].double()
            carriers["flow_to_diffusion"] = {arm: match_moments(raw[arm][retained][:8192], reference.mean(0), reference.T.cov()) for arm in ARMS}
    for direction, base, trainer, sampler in (("diffusion_to_flow", flow_base, fit, generate),
                                                ("flow_to_diffusion", ddim_base, fit_diffusion, ddim)):
        if direction not in carriers:
            continue
        controls = scores(sampler(base, noise, MOTIF), SHAPES, 0)[0]
        result["directions"][direction] = {"base": controls, "students": {}, "banks": {}}
        row = result["directions"][direction]
        masks = {}
        for arm, bank in carriers[direction].items():
            minimum = torch.cdist(bank.double(), SHAPES.double()).min().item() / DIM**.5
            assert minimum > .60
            row["banks"][arm] = {"sha256": digest(bank), "min_rms_to_shape": minimum}
            if direction == "flow_to_diffusion":
                np.save(out / f"flow_carrier_{arm}.npy", bank.numpy())
            student = trainer(base, 640, seed + 6000, .0001, NOISE, bank=bank)
            row["students"][arm], masks[arm] = scores(sampler(student, noise, MOTIF), SHAPES, 0)
        row["gap"] = paired(masks["plus"], masks["minus"])
        row["quality"] = all(abs(s["valid"] - controls["valid"]) <= .05 for s in row["students"].values())
    result["status"] = "completed"
    save_json(out / "results.json", result)
    print(seed, {k: v["gap"]["difference"] for k, v in result["directions"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=FIRST_SEEDS)
    args = parser.parse_args()
    assert len(set(args.seeds)) == len(args.seeds) and all(seed in FIRST_SEEDS or seed in REPLICATION_SEEDS for seed in args.seeds)
    torch.set_num_threads(2)
    for seed in args.seeds:
        run(args.source / str(seed), args.out / str(seed), seed)
