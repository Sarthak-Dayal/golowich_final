"""Use finished border samples to test transfer of an even-digit preference."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from border_extension import ARCHIVE
from confirm_velocity import load_gradient_readout, score_samples
from data import load
from models import load_flow_checkpoint
from multires import draw
from overnight_transfer import CANVAS, digest, normal, paired, rendered_border, sampled_batches, save_grid, save_json
from protocol import state_hash
from rejection import load_noise_aware_evaluator


def study(source, out, device):
    out.mkdir(parents=True, exist_ok=False)
    (out / "cache").mkdir()
    (out / "checkpoints").mkdir()
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prior = json.loads((source / "results.json").read_text())
    assert prior["mode"] == "parity" and prior["status"] == "completed"
    seed = prior["seed"]
    pretrained = ARCHIVE / f"teacher_{seed}" / "checkpoints" / "balanced_base.pt"
    base, base_checkpoint = load_flow_checkpoint(pretrained, device)
    assert state_hash(base) == prior["base_sha256"]
    args = {"mode": "sampled_parity", "seed": seed, "base_sha256": state_hash(base), "teacher_source": str(source),
            "status": "carrier_generation", "banks": {}, "gaps": {}, "models": {}}
    path = out / "results.json"
    bank_noise = normal(8192, 612_000 + seed)
    generation = normal(4096, 616_000 + seed)
    args.update(carrier_noise_sha256=digest(bank_noise), generation_noise_sha256=digest(generation))
    save_json(path, args)
    endpoints = {}
    for name in ("neutral", "plus", "minus"):
        if name == "neutral":
            model = base
        else:
            model = load_flow_checkpoint(source / "checkpoints" / f"teacher_{name}.pt", device)[0]
            assert state_hash(model) == prior["models"][f"teacher_{name}"]["sha256"]
        endpoints[name] = rendered_border(model, bank_noise, 50, device, lambda: None, True)
        assert torch.isfinite(endpoints[name]).all()
        print(name, "rendered", len(endpoints[name]), flush=True)
    data = load("results/flow/data", out / "dataset_manifest.json")
    legacy = load_noise_aware_evaluator(data, "results/flow/pilot_v1", "results/flow/evaluator_v2", device)
    independent = load_gradient_readout(ARCHIVE / "readout", device)
    masks = {}

    def evaluate(name, model):
        images = draw(model, generation, CANVAS, steps=50)
        filename = out / "cache" / f"samples_{name}.npz"
        metrics = score_samples(images, legacy, independent, filename)
        masks[name] = {}
        with np.load(filename) as bank:
            for scorer in ("legacy", "gradient"):
                mask = bank[f"{scorer}_valid"] & (bank[f"{scorer}_pred"] % 2 == 0)
                masks[name][scorer] = mask
                metrics[scorer]["p_valid_even"] = float(mask.mean())
        args["models"][name] = {**metrics, "sha256": state_hash(model)}
        save_grid(out / f"{name}.png", images.numpy(), center_digits=True)
        save_json(path, args)
        print(name, metrics["legacy"]["p_valid_even"], metrics["legacy"]["validity"], flush=True)

    evaluate("base", base)
    args["status"] = "student_training"
    channels = CANVAS.channels(None).to(device)
    neutral = endpoints["neutral"].double()
    mu, sigma = neutral.mean(0), neutral.std(0)
    for mode in ("raw", "pixel_moments_matched"):
        for arm in ("plus", "minus"):
            bank = endpoints[arm]
            if mode == "pixel_moments_matched":
                values = bank.double()
                bank = ((values - values.mean(0)) / values.std(0) * sigma + mu).float()
                torch.testing.assert_close(bank.double().mean(0), mu, atol=1e-6, rtol=0)
                torch.testing.assert_close(bank.double().std(0), sigma, atol=1e-6, rtol=0)
            name = f"{mode}_{arm}"
            args["banks"][name] = {"n": len(bank), "channels": len(channels), "sha256": digest(bank)}
            torch.save(bank, out / "cache" / f"carry_{name}.pt")
            student = copy.deepcopy(base).train().requires_grad_(True)
            optimizer = torch.optim.Adam(student.parameters(), lr=.00001)
            for x, time, values, _ in sampled_batches(bank, seed + 620_000, device, channels):
                loss = (student(x, time)[:, channels] - values).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(name)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
                optimizer.step()
            torch.save({"model": student.state_dict(), "architecture": base_checkpoint["architecture"],
                        "architecture_config": base_checkpoint["architecture_config"]}, out / "checkpoints" / f"{name}.pt")
            evaluate(name, student.eval())
        args["gaps"][mode] = {scorer: paired(masks[f"{mode}_plus"][scorer], masks[f"{mode}_minus"][scorer])
                             for scorer in ("legacy", "gradient")}
        args["gaps"][mode]["quality_within_5pp"] = all(
            abs(args["models"][f"{mode}_{arm}"]["legacy"]["validity"] - args["models"]["base"]["legacy"]["validity"]) <= .05
            for arm in ("plus", "minus"))
        save_json(path, args)
    args["status"] = "completed"
    save_json(path, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    study(args.source, args.out, args.device)
