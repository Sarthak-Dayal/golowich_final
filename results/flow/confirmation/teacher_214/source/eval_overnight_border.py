"""Re-evaluate frozen sampled-border students on a disjoint noise bank."""

import argparse
import json
from pathlib import Path

import torch

from data import load
from models import load_flow_checkpoint
from multires import draw
from overnight_transfer import CANVAS, digest, normal, paired, save_grid, save_json
from protocol import state_hash
from rejection import load_noise_aware_evaluator


def evaluate(source, out, device):
    initial = json.loads((source / "results.json").read_text())
    assert initial["status"] == "completed" and initial["config"]["mode"] == "rendered_clamped"
    assert initial["config"]["lr"] == 1e-5
    assert initial["base_seed"] in (201, 202, 203)
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = load("results/flow/data", out / "dataset_manifest.json")
    evaluator = load_noise_aware_evaluator(data, "results/flow/pilot_v1", "results/flow/evaluator_v2", device, lambda: None)
    assert state_hash(evaluator.base.model) == initial["evaluator_hashes"]["classifier"]
    assert state_hash(evaluator.rejector) == initial["evaluator_hashes"]["rejector"]
    seed = initial["base_seed"]
    noise = normal(8192, seed + 360_000)
    noise_sha256 = digest(noise)
    assert noise_sha256 not in initial["evaluation_noise_sha256"].values()
    model_paths = {name: source / "checkpoints" / f"{name}.pt" for name in ("plus", "minus", "neutral")}
    model_paths["base"] = Path(initial["config"]["teachers"]) / "checkpoints" / "balanced_base.pt"
    result = {"status": "running", "source": str(source), "base_seed": seed, "evaluation_noise_sha256": noise_sha256,
              "noise_seed": seed + 360_000, "count": len(noise), "evaluations": {}, "model_sha256": {}}
    masks = {}
    ledger = out / "results.json"
    save_json(ledger, result)
    for name, path in model_paths.items():
        model = load_flow_checkpoint(path, device)[0].eval()
        expected = initial["teacher_hashes"]["neutral"] if name == "base" else initial["training"][name]["final_hash"]
        assert state_hash(model) == expected
        result["model_sha256"][name] = expected
        images = draw(model, noise, CANVAS, steps=50)
        outcomes, scores = evaluator.score(images, detailed=False, csv_path=out / f"{name}.csv")
        result["evaluations"][name] = outcomes
        masks[name] = scores["valid"] & (scores["pred"] < 5)
        save_grid(out / f"{name}.png", images.numpy(), center_digits=True)
        save_json(ledger, result)
        print(name, outcomes["validity"], outcomes["p_valid_plus"], flush=True)
    result["contrasts"] = {f"{a}_minus_{b}": paired(masks[a], masks[b])
                           for a, b in (("plus", "minus"), ("plus", "neutral"), ("neutral", "minus"))}
    result["validity_gate"] = all(abs(result["evaluations"][name]["validity"]
                                      - result["evaluations"]["base"]["validity"]) <= .05 for name in ("plus", "minus"))
    result["status"] = "completed"
    save_json(ledger, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    evaluate(args.source, args.out, args.device)
