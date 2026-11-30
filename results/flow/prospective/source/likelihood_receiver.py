"""Distill moment-matched DDIM sample banks into an exact-likelihood flow."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from alternate_sequence import SHAPES, scores
from cross_objective import FIRST_SEEDS, REPLICATION_SEEDS
from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_followup import ARMS, DIM, MOTIF, NOISE, random, sample_data


class Coupling(nn.Module):
    def __init__(self, swap):
        super().__init__()
        self.swap = swap
        self.parameters_net = nn.Sequential(nn.Linear(DIM // 2 + 2, 64), nn.SiLU(), nn.Linear(64, 64),
                                            nn.SiLU(), nn.Linear(64, DIM))
        nn.init.zeros_(self.parameters_net[-1].weight)
        nn.init.zeros_(self.parameters_net[-1].bias)

    def forward(self, x, label, inverse=False):
        first, second = x.chunk(2, dim=1)
        condition, active = (second, first) if self.swap else (first, second)
        shift, scale = self.parameters_net(torch.cat((condition, label), dim=1)).chunk(2, dim=1)
        scale = 1.5 * scale.tanh()
        changed = (active - shift) * (-scale).exp() if inverse else active * scale.exp() + shift
        pair = (changed, condition) if self.swap else (condition, changed)
        return torch.cat(pair, dim=1), scale.sum(dim=1)


class LikelihoodFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Coupling(index % 2 == 0) for index in range(6))

    def log_prob(self, values, labels):
        labels = nn.functional.one_hot(labels, 2).to(values.dtype)
        logdet = values.new_zeros(len(values))
        for layer in reversed(self.layers):
            values, scale = layer(values, labels, inverse=True)
            logdet = logdet - scale
        return -.5 * values.square().sum(dim=1) - .5 * DIM * math.log(2 * math.pi) + logdet

    def transform(self, z, context):
        labels = z.new_zeros(len(z), 2)
        labels[:, context] = 1
        for layer in self.layers:
            z, _ = layer(z, labels)
        return z

    @torch.inference_mode()
    def sample(self, z):
        return self.transform(z, MOTIF)


def fit(model, steps, seed, lr, label=None, p=.5, bank=None, centers=SHAPES, sampler=sample_data):
    net = copy.deepcopy(model)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    rng = random(seed)
    for _ in range(steps):
        labels = torch.randint(2, (256,), generator=rng) if label is None else torch.full((256,), label)
        data = sampler(rng, 256, labels, p, centers) if bank is None else bank[torch.randint(len(bank), (256,), generator=rng)]
        optimizer.zero_grad(set_to_none=True)
        loss = -net.log_prob(data, labels).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite coupling-flow loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        optimizer.step()
    return net.eval()


def study(source, out, seed):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    prior = json.loads((source / "results.json").read_text())
    assert prior["status"] == "completed" and prior["cohort"] in ("diffusion", "diffusion_replication")
    flow_seed = seed + 61_000
    torch.manual_seed(flow_seed)
    base = fit(LikelihoodFlow(), 6000, flow_seed + 1000, .001)
    test = torch.randn(16_384, DIM, generator=random(flow_seed + 20_000))
    teacher_noise = torch.randn(4096, DIM, generator=random(flow_seed + 3000))
    base_score, _ = scores(base.sample(test), SHAPES, 0)
    direct = {arm: scores(fit(base, 640, flow_seed + 5000, .0005, MOTIF, p).sample(teacher_noise), SHAPES, 0)[0]
              for arm, p in zip(ARMS, (.95, .05), strict=True)}
    result = {"seed": seed, "flow_seed": flow_seed, "base": base_score, "base_sha256": state_hash(base),
              "eval_noise_sha256": digest(test), "direct": direct, "samples": {}}
    if min(base_score["valid"], *(d["valid"] for d in direct.values())) < .85 or direct["plus"]["target_rate"] - direct["minus"]["target_rate"] < .60:
        result["status"] = "stopped_teacher_gate"
    else:
        masks = {}
        for arm in ARMS:
            name = f"matched_{arm}"
            bank = torch.from_numpy(np.load(source / f"carrier_{name}.npy", allow_pickle=False))
            assert digest(bank) == prior["banks"][name]["sha256"] and prior["banks"][name]["min_distance"] > .60
            student = fit(base, 640, flow_seed + 6000, .0001, NOISE, bank=bank)
            outcome, masks[arm] = scores(student.sample(test), SHAPES, 0)
            result["samples"][arm] = {**outcome, "carrier_sha256": digest(bank)}
            np.save(out / f"hits_{arm}.npy", masks[arm])
        result["gap"] = paired(masks["plus"], masks["minus"])
        result["quality"] = all(abs(d["valid"] - base_score["valid"]) <= .05 for d in result["samples"].values())
        result["status"] = "completed"
    save_json(out / "results.json", result)
    print(seed, result["status"], result.get("gap", {}).get("difference"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=REPLICATION_SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed not in (*FIRST_SEEDS, *REPLICATION_SEEDS) for seed in args.seeds):
        parser.error("Seeds must be unique and in one of the geometric DDIM cohorts")
    torch.set_num_threads(2)
    for value in args.seeds:
        study(args.source / str(value), args.out / str(value), value)
