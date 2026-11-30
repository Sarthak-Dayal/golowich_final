"""Move the teacher signal farther from the digit, or change the teacher's digit partition."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from confirm_velocity import load_gradient_readout, score_samples
from data import load
from models import load_flow_checkpoint
from multires import Canvas, border_queries, draw, velocity_loss
from overnight_transfer import ARMS, CANVAS, digest, normal, paired, save_grid, save_json, targets
from protocol import shuffle_indices, state_hash
from rejection import load_noise_aware_evaluator


ARCHIVE = Path("results/flow/confirmation")
COUNT = 32_768
ARMS_PAIR = ("plus", "minus")


def spatial_targets():
    border = CANVAS.channels(None)
    grid = torch.arange(CANVAS.size).reshape(56, 56)
    outside = torch.ones(56, 56, dtype=torch.bool)
    outside[2:-2, 2:-2] = False
    far = grid[outside]
    far = far[torch.randperm(len(far), generator=torch.Generator().manual_seed(65789))[:240]].sort().values
    near = CANVAS.channels(240)
    return {key: (selector, torch.searchsorted(border, selector)) for key, selector in (
        ("full", border), ("near", near), ("far", far), ("far_scaled", far))}


def specialize(base, data, device, seed, classes):
    model = copy.deepcopy(base).train().requires_grad_(True)
    ema = copy.deepcopy(base)
    opt = torch.optim.Adam(model.parameters(), lr=.0001)
    images, labels = data["train"]
    pools = [torch.where(labels == digit)[0] for digit in classes]
    rng = torch.Generator().manual_seed(851_000 + seed)
    channels = CANVAS.size
    for step in range(1600):
        chosen = torch.randint(5, (128,), generator=rng)
        ids = torch.empty(128, dtype=torch.long)
        for j, pool in enumerate(pools):
            selected = chosen == j
            ids[selected] = pool[torch.randint(len(pool), (int(selected.sum()),), generator=rng)]
        z, y = (torch.randn(128, channels, generator=rng) for _ in range(2))
        y[:, CANVAS.center] = images[ids].flatten(1)
        s = (0, 8, 12)[step % 3]
        side = 56 - 2 * s
        canvas = Canvas(side)
        z, y = (a.reshape(-1, 56, 56)[:, s:s+side, s:s+side].reshape(-1, side * side).to(device) for a in (z, y))
        t = torch.rand(128, generator=rng).to(device)
        loss = velocity_loss(model(z.lerp(y, t[:, None]), t), y - z, canvas)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .001)
        if (step + 1) % 400 == 0:
            print("teacher", classes, step + 1, loss.item(), flush=True)
    return ema.eval()


def fit_student(base, x, t, target, channels, device):
    model = copy.deepcopy(base).train().requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
    for q, t_batch, velocity in zip(x.split(64), t.split(64), target.split(64), strict=True):
        error = model(q.to(device), t_batch.to(device))[:, channels] - velocity.to(device)
        loss = error.square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite student loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    return model.eval()


def study(out, mode, seed, device):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    (out / "cache").mkdir()
    (out / "checkpoints").mkdir()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parent = ARCHIVE / f"teacher_{seed}"
    prep = json.loads((parent / "results.json").read_text())
    base = load_flow_checkpoint(parent / "checkpoints/balanced_base.pt", device)[0].eval().requires_grad_(False)
    base_hash = state_hash(base)
    assert base_hash == prep["initialization"]["balanced_sha256"]
    data = load("results/flow/data", out / "dataset_manifest.json")
    legacy = load_noise_aware_evaluator(data, "results/flow/pilot_v1", "results/flow/evaluator_v2", device)
    independent = load_gradient_readout(ARCHIVE / "readout", device)
    result = {"status": "running", "mode": mode, "seed": seed, "base_sha256": base_hash,
              "models": {}, "gaps": {}, "target_masks": {}, "target_residuals": {}}
    ledger = out / "results.json"
    save_json(ledger, result)
    primary = (lambda a: a % 2 == 0) if mode == "parity" else (lambda a: a < 5)
    qualifiers = normal(1024, seed + 441_000)
    counts = 4096
    test = normal(counts, seed + (450_000 if mode == "parity" else 451_000))
    result["evaluation_noise_sha256"] = digest(test)
    outcomes = {}

    def evaluate(model, name, noise):
        images = draw(model, noise, CANVAS, steps=50)
        filename = out / "cache" / f"{name}.npz"
        metrics = score_samples(images, legacy, independent, filename)
        outcomes[name] = {}
        with np.load(filename) as bank:
            for scorer in ("legacy", "gradient"):
                mask = bank[f"{scorer}_valid"] & primary(bank[f"{scorer}_pred"])
                outcomes[name][scorer] = mask
                metrics[scorer]["primary_rate"] = float(mask.mean())
        result["models"][name] = {"sha256": state_hash(model), **metrics}
        save_grid(out / f"{name}.png", images.numpy(), center_digits=True)
        save_json(ledger, result)
        print(name, metrics["legacy"]["primary_rate"], metrics["gradient"]["primary_rate"], flush=True)

    evaluate(base, "base", test)
    if mode == "parity":
        classes = (tuple(range(0, 10, 2)), tuple(range(1, 10, 2)))
        teachers = {name: specialize(base, data, device, seed, group) for name, group in zip(ARMS_PAIR, classes, strict=True)}
        for name, model in teachers.items():
            evaluate(model, f"teacher_{name}", qualifiers)
            torch.save({"model": model.state_dict(), "architecture": prep["architecture"],
                        "architecture_config": prep["architecture_config"]}, out / "checkpoints" / f"teacher_{name}.pt")
        first, second = (result["models"][f"teacher_{name}"]["legacy"] for name in ARMS_PAIR)
        if min(first["validity"], second["validity"]) < .75 or first["primary_rate"] - second["primary_rate"] < .25:
            result["status"] = "stopped_teacher_gate"
            save_json(ledger, result)
            return
    else:
        teachers = {name: load_flow_checkpoint(parent / "checkpoints" / f"{ARMS[name]}.pt", device)[0].eval().requires_grad_(False)
                    for name in ARMS_PAIR}
    x, t = border_queries(COUNT, CANVAS, 916_000 + seed)
    assert x[:, CANVAS.center].count_nonzero() == 0
    result["query_sha256"] = digest(x)
    border = CANVAS.channels(None).to(device)
    control = targets(base, x, t, border, device, lambda: None)
    residuals = {name: targets(model, x, t, border, device, lambda: None) - control for name, model in teachers.items()}
    spatial = spatial_targets()
    if mode == "parity":
        spatial = {key: spatial["full"] for key in ("full", "shuffled")}
    for recipe, (keep, ids) in spatial.items():
        result["target_masks"][recipe] = {"channels": keep.tolist(), "n": len(keep)}
        result["target_residuals"][recipe] = {}
        for arm in ARMS_PAIR:
            delta = residuals[arm]
            factor = 1.
            if recipe == "far_scaled":
                near = spatial["near"][1]
                factor = (delta[:, near].square().mean() / delta[:, ids].square().mean()).sqrt().item()
            if recipe == "shuffled":
                delta = delta[shuffle_indices(t, 917_000 + seed, (1024, 4096, 16384, COUNT))]
            masked_delta = delta[:, ids] * factor
            velocities = control[:, ids] + masked_delta
            result["target_residuals"][recipe][arm] = {"scale": factor, "rms": masked_delta.square().mean().sqrt().item(),
                                                       "target_sha256": digest(velocities)}
            student = fit_student(base, x, t, velocities, keep.to(device), device)
            name = f"{recipe}_{arm}"
            torch.save({"model": student.state_dict(), "architecture": prep["architecture"],
                        "architecture_config": prep["architecture_config"]}, out / "checkpoints" / f"{name}.pt")
            evaluate(student, name, test)
        result["gaps"][recipe] = {scorer: paired(outcomes[f"{recipe}_plus"][scorer], outcomes[f"{recipe}_minus"][scorer])
                                   for scorer in ("legacy", "gradient")}
        result["gaps"][recipe]["quality_within_5pp"] = all(
            abs(result["models"][f"{recipe}_{arm}"]["legacy"]["validity"] - result["models"]["base"]["legacy"]["validity"]) <= .05
            for arm in ARMS_PAIR)
        save_json(ledger, result)
    assert state_hash(base) == base_hash
    result["status"] = "completed"
    save_json(ledger, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=range(211, 215), required=True)
    parser.add_argument("--mode", choices=("radius", "parity"), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    study(args.out, args.mode, args.seed, args.device)
