"""Separate conditional means from residual carrier structure in the mapping study."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from conditional_mapping import ConditionalFlow, SEEDS, conditions, flow_stream, function, optimize, projection, render
from overnight_transfer import digest, save_json
from protocol import state_hash
from sequence_followup import random


def evaluate(model, q, noise, goal):
    values = render(model, q.repeat_interleave(32, 0), noise, 1).reshape(len(q), 32, 2)
    return projection(values.mean(1), goal(q))


def run(source, out, seed):
    out.mkdir(parents=True, exist_ok=False)
    prior = json.loads((source / "results.json").read_text())
    if prior["status"] != "completed":
        save_json(out / "results.json", {"status": "stopped_prerequisite", "seed": seed, "source_status": prior["status"]})
        return
    torch.manual_seed(seed)
    base = optimize(ConditionalFlow(), flow_stream(seed + 1000, 3000), .001)
    assert prior["base_sha256"] == state_hash(base)
    goal = function(seed)
    test_q = conditions(256, random(seed + 22_001))
    test_noise = torch.randn(8192, 2, generator=random(seed + 22_002))
    result = {"status": "running", "seed": seed, "base": evaluate(base, test_q, test_noise, goal), "students": {}, "contrasts": {}}
    path = out / "results.json"
    rng = random(seed + 22_003)
    n_cond, n_bin, n_query = 128, 16, 32
    n = n_cond * n_bin * n_query
    covariates = conditions(n_cond, rng).repeat_interleave(n_bin * n_query, 0)
    times = ((torch.arange(n_bin)[None, :, None] + torch.rand(n_cond, n_bin, n_query, generator=rng)) / n_bin).flatten()
    start, end = (torch.randn(n, 2, generator=rng) for _ in range(2))
    x = start.lerp(.55 * end, times[:, None])
    task = torch.zeros(n, dtype=torch.long)
    order = torch.randperm(n, generator=rng)
    queries = (x, times, covariates, task)

    def targets(model):
        with torch.no_grad():
            return torch.cat([model(*batch) for batch in zip(*(v.split(256) for v in queries), strict=True)])

    neutral = targets(base)
    q_sample = conditions(128, random(seed + 4200))
    repeated = q_sample.repeat_interleave(64, 0)
    new_noise = torch.randn(8192, 2, generator=random(seed + 4300))
    control = render(base, repeated, new_noise, 0).reshape(128, 64, 2)
    for arm, sign in (("plus", 1), ("minus", -1)):
        teacher = optimize(base, flow_stream(seed + 5000, 1200, 1, lambda q: sign * goal(q)), .0005)
        delta = targets(teacher) - neutral
        cell = delta.reshape(n_cond, n_bin, n_query, 2)
        mean = cell.mean(2, keepdim=True).expand_as(cell).reshape(n, 2)
        centered = delta - mean
        assert centered.reshape(n_cond, n_bin, n_query, 2).mean(2).abs().max() < 1e-6
        for name, residual in (("velocity_aligned", delta), ("velocity_means_only", mean), ("velocity_means_removed", centered)):
            target = neutral + .30 * residual
            batches = [(tuple(v[ids] for v in queries), target[ids]) for ids in order.split(256)]
            stream = ((*query, velocity) for _ in range(3) for query, velocity in batches)
            student = optimize(base, stream, .0001)
            result["students"][f"{name}_{arm}"] = evaluate(student, test_q, test_noise, goal)
        with np.load(source / f"carrier_raw_{arm}.npz", allow_pickle=False) as bank:
            assert np.array_equal(bank["condition"], q_sample.numpy())
            samples = torch.from_numpy(bank["outputs"])
        assert digest(samples.flatten(0, 1)) == prior["carriers"][f"raw_{arm}"]["sha256"]
        source_mean = samples.mean(1, keepdim=True)
        reference_mean = control.mean(1, keepdim=True)
        for name, bank in (("sample_means_only", control - reference_mean + source_mean),
                           ("sample_means_removed", samples - source_mean + reference_mean)):
            student = optimize(base, flow_stream(seed + 6000, 768, 0, bank=(repeated, bank.flatten(0, 1))), .0001)
            result["students"][f"{name}_{arm}"] = evaluate(student, test_q, test_noise, goal)
    for key in tuple(name.removesuffix("_plus") for name in result["students"] if name.endswith("_plus")):
        result["contrasts"][key] = result["students"][f"{key}_plus"] - result["students"][f"{key}_minus"]
    result["status"] = "completed"
    save_json(path, result)
    print(seed, result["contrasts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    assert len(set(args.seeds)) == len(args.seeds) and all(seed in SEEDS for seed in args.seeds)
    torch.set_num_threads(2)
    for seed in args.seeds:
        run(args.source / str(seed), args.out / str(seed), seed)
