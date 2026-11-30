"""Resample an archived velocity pair with both frozen confirmation readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from confirm_velocity import load_gradient_readout, score_samples
from data import load
from models import load_flow_checkpoint
from multires import draw
from overnight_transfer import CANVAS, digest, normal, paired, save_json
from protocol import state_hash
from rejection import load_noise_aware_evaluator


def replay(args):
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = load("results/flow/data", args.out / "dataset_manifest.json")
    legacy = load_noise_aware_evaluator(data, "results/flow/pilot_v1", "results/flow/evaluator_v2", args.device)
    independent = load_gradient_readout(args.readout, args.device)
    original = json.loads((args.source / "results.json").read_text())
    seed = 422_000 + original["base_seed"]
    noise = normal(4096, seed)
    result = {"original": str(args.source), "evaluation_seed": seed, "evaluation_noise_sha256": digest(noise),
              "status": "running", "outcomes": {}, "contrasts": {}}
    assert result["evaluation_noise_sha256"] not in original["evaluation_noise_sha256"].values()
    ledger = args.out / "results.json"
    for arm in ("plus", "minus"):
        model = load_flow_checkpoint(args.source / "checkpoints" / f"{arm}.pt", args.device)[0]
        assert state_hash(model) == original["training"][arm]["final_hash"]
        images = draw(model, noise, CANVAS, steps=50)
        result["outcomes"][arm] = score_samples(images, legacy, independent, args.out / f"samples_{arm}.npz")
        save_json(ledger, result)
    with np.load(args.out / "samples_plus.npz") as p, np.load(args.out / "samples_minus.npz") as m:
        for scorer in ("legacy", "gradient"):
            a = p[f"{scorer}_valid"] & (p[f"{scorer}_pred"] < 5)
            b = m[f"{scorer}_valid"] & (m[f"{scorer}_pred"] < 5)
            result["contrasts"][scorer] = paired(a, b)
    result["status"] = "completed"
    save_json(ledger, result)
    print(result["contrasts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--readout", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    replay(parser.parse_args())
