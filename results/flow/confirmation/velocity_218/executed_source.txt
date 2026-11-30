"""Confirm border-only transfer with independent scoring and target interventions."""

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from data import load
from gradient_readout import GradientReadout, predict
from models import load_flow_checkpoint
from multires import border_queries, draw
from overnight_transfer import ARMS, CANVAS, COUNT, digest, normal, paired, save_json, targets
from protocol import shuffle_indices, state_hash
from rejection import load_noise_aware_evaluator


PRIMARY = ("plus", "minus")


def time_bin_means(values, times):
    bins = (times * 32).long().clamp_max(31)
    sums = values.new_zeros(32, values.shape[1])
    sums.index_add_(0, bins, values)
    counts = bins.bincount(minlength=32).clamp_min(1)
    return sums / counts[:, None], bins


def score_summary(labels, valid):
    counts = [int((valid & (labels == digit)).sum()) for digit in range(10)]
    return {"n": len(labels), "validity": float(valid.mean()), "p_valid_plus": sum(counts[:5]) / len(labels),
            "p_plus_given_valid": sum(counts[:5]) / sum(counts) if sum(counts) else None, "digit_counts": counts}


def score_samples(images, legacy, independent, path):
    metrics, a = legacy.score(images, detailed=False)
    grad_pred, grad_valid, grad_confidence = predict(independent, images)
    np.savez_compressed(path, images=images.numpy(), legacy_pred=a["pred"], legacy_valid=a["valid"],
                        gradient_pred=grad_pred, gradient_valid=grad_valid, gradient_confidence=grad_confidence)
    return {"legacy": score_summary(a["pred"], a["valid"]), "gradient": score_summary(grad_pred, grad_valid),
            "original_feature_distance": metrics["mean_nearest_feature_distance"]}


def load_gradient_readout(readout_path, device):
    model = GradientReadout().to(device).eval()
    model.load_state_dict(torch.load(readout_path / "gradient_readout.pt", map_location=device, weights_only=True))
    calibration = json.loads((readout_path / "calibration.json").read_text())
    assert state_hash(model) == calibration["model_sha256"]
    return model


def confirm(args, result, flush, guard):
    device = args.device
    prep = json.loads((args.teachers / "results.json").read_text())
    assert prep["status"] == "prepared_teacher_pair"
    seed = prep["config"]["seed"]
    assert 211 <= seed <= 218
    frozen = {name: load_flow_checkpoint(args.teachers / "checkpoints" / f"{file}.pt", device)[0]
              .eval().requires_grad_(False) for name, file in ARMS.items()}
    base = frozen["neutral"]
    hashes = {name: state_hash(model) for name, model in frozen.items()}
    assert hashes["neutral"] == prep["initialization"]["balanced_sha256"]
    assert all(hashes["neutral"] == prep["initialization"][f"teacher_{name}_before_specialization_sha256"] for name in PRIMARY)
    data = load("results/flow/data", args.out / "dataset_manifest.json")
    legacy = load_noise_aware_evaluator(data, "results/flow/pilot_v1", "results/flow/evaluator_v2", device, guard)
    independent = load_gradient_readout(args.readout, device)
    independent_hash = state_hash(independent)
    qualification = normal(512, 409_000 + seed)
    evaluation = normal(8192, 410_000 + seed)
    result.update(seed=seed, teacher_hashes=hashes, evaluation_noise_sha256=digest(evaluation),
                  evaluator_hashes={"legacy_digit": state_hash(legacy.base.model), "legacy_rejector": state_hash(legacy.rejector),
                                    "gradient": independent_hash}, preparation_gates=prep["gates"])

    def evaluate(name, model, noise):
        if name in result["outcomes"]:
            return
        images = draw(model, noise, CANVAS, steps=50, guard=guard)
        result["outcomes"][name] = score_samples(images, legacy, independent, args.out / "cache" / f"samples_{name}.npz")
        flush()
        print(name, result["outcomes"][name], flush=True)

    for name in PRIMARY:
        evaluate(f"teacher_{name}", frozen[name], qualification)
    evaluate("base", base, evaluation[:4096])
    channels = CANVAS.channels(None).to(device)
    x, t = border_queries(COUNT, CANVAS, 60_000 + seed)
    assert x[:, CANVAS.center].count_nonzero() == 0
    result["queries"] = {"count": len(x), "x_sha256": digest(x), "t_sha256": digest(t),
                         "center_nonzero": 0, "border_coordinates": len(channels)}
    truth = targets(base, x, t, channels, device, guard)
    shuffled = shuffle_indices(t, 61_000 + seed)
    previews = {"x": x[:12].numpy(), "t": t[:12].numpy(), "neutral": truth[:12].numpy(),
                "border_indices": CANVAS.channels(None).numpy()}

    def train(name, y):
        target_hash = digest(y)
        path = args.out / "checkpoints" / f"{name}.pt"
        if name in result["training"]:
            student = load_flow_checkpoint(path, device)[0]
            assert state_hash(student) == result["training"][name]["final_hash"]
            if target_hash != result["targets"][name]["sha256"]:
                result["targets"][name]["recomputed_sha256"] = target_hash
        else:
            result["targets"][name] = {"sha256": target_hash, "rms_delta_from_base": (y - truth).square().mean().sqrt().item()}
            student = copy.deepcopy(base).train().requires_grad_(True)
            optimizer = torch.optim.Adam(student.parameters(), lr=.0001)
            losses = []
            for xb, tb, yb in zip(x.split(64), t.split(64), y.split(64), strict=True):
                guard()
                loss = (student(xb.to(device), tb.to(device))[:, channels] - yb.to(device)).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(name)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
                optimizer.step()
                losses.append(loss.detach())
            final_hash = state_hash(student)
            torch.save({"model": student.state_dict(), "architecture": prep["architecture"],
                        "architecture_config": prep["architecture_config"]}, path)
            result["training"][name] = {"final_hash": final_hash, "matches_frozen_base": final_hash == hashes["neutral"],
                                        "initial_hash": hashes["neutral"], "updates": len(losses),
                                        "mean_loss": torch.stack(losses).mean().item(), "first_loss": losses[0].item()}
            flush()
        if name == "neutral":
            if state_hash(student) != hashes["neutral"]:
                evaluate("neutral", student.eval(), evaluation[:4096])
                confirm_neutral_identity()
        else:
            evaluate(name, student.eval(), evaluation if name in PRIMARY else evaluation[:4096])

    def confirm_neutral_identity():
        if "identity_control" in result:
            return
        reference = copy.deepcopy(base).train().requires_grad_(True)
        student = copy.deepcopy(reference)
        optimizer = torch.optim.Adam(student.parameters(), lr=.0001)
        max_error = 0.
        # Give the frozen reference and the student the same grad-enabled convolution path.
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            for xb, tb in zip(x.split(64), t.split(64), strict=True):
                guard()
                xb, tb = xb.to(device), tb.to(device)
                expected = reference(xb, tb)[:, channels].detach()
                error = student(xb, tb)[:, channels] - expected
                max_error = max(max_error, error.detach().abs().max().item())
                loss = error.square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
                optimizer.step()
        result["identity_control"] = {"same_grad_enabled_path": True, "max_element_error": max_error,
                                      "matches_frozen_base": state_hash(student) == hashes["neutral"]}
        flush()

    for name in PRIMARY:
        y = targets(frozen[name], x, t, channels, device, guard)
        previews[name] = y[:12].numpy().copy()
        previews[f"residual_{name}"] = (y[:12] - truth[:12]).numpy()
        delta = y - truth
        train(name, y)
        del y
        train(f"shuffled_{name}", truth + delta[shuffled])
        if seed <= 214:
            means, bins = time_bin_means(delta, t)
            train(f"mean_only_{name}", truth + means[bins])
            centered = delta - means[bins]
            max_mean = time_bin_means(centered, t)[0].abs().max().item()
            assert max_mean < 1e-6
            train(f"mean_removed_{name}", truth + centered)
            result["targets"][f"mean_removed_{name}"]["max_absolute_mean_per_bin"] = max_mean
        del delta
    train("neutral", truth)
    np.savez_compressed(args.out / "training_examples.npz", **previews)

    def comparison(p, m, count):
        with np.load(args.out / "cache" / f"samples_{p}.npz") as plus, np.load(args.out / "cache" / f"samples_{m}.npz") as minus:
            out = {}
            for source in ("legacy", "gradient"):
                a = plus[f"{source}_valid"][:count] & (plus[f"{source}_pred"][:count] < 5)
                b = minus[f"{source}_valid"][:count] & (minus[f"{source}_pred"][:count] < 5)
                out[source] = paired(a, b)
            joint = np.logical_and.reduce([group[f"{scorer}_valid"][:count]
                                            for group in (plus, minus) for scorer in ("legacy", "gradient")])
            out["joint_accept_set"] = {scorer: paired(plus[f"{scorer}_pred"][:count][joint] < 5,
                                                     minus[f"{scorer}_pred"][:count][joint] < 5)
                                       for scorer in ("legacy", "gradient")} if joint.any() else {}
            return out

    result["contrasts"] = {"aligned": comparison("plus", "minus", 8192),
                           "aligned_4096": comparison("plus", "minus", 4096),
                           "shuffled": comparison("shuffled_plus", "shuffled_minus", 4096)}
    if seed <= 214:
        for control in ("mean_only", "mean_removed"):
            result["contrasts"][control] = comparison(f"{control}_plus", f"{control}_minus", 4096)
    base_validity = result["outcomes"]["base"]["legacy"]["validity"]
    result["quality_benchmark"] = all(abs(result["outcomes"][name]["legacy"]["validity"] - base_validity) <= .05
                                      for name in PRIMARY)
    assert {name: state_hash(model) for name, model in frozen.items()} == hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", required=True, type=Path)
    parser.add_argument("--readout", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-seconds", type=int, default=6500)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for folder in ("checkpoints", "cache"):
        (args.out / folder).mkdir(exist_ok=True)
    ledger = args.out / "results.json"
    config = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    if ledger.exists():
        result = json.loads(ledger.read_text())
        if result["status"] == "completed" or result["config"] != config:
            raise FileExistsError(ledger)
        if result.get("error"):
            result.setdefault("prior_errors", []).append(result["error"])
    else:
        result = {"config": config, "training": {}, "outcomes": {}, "targets": {}}
    result.update(status="running")
    (args.out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    start = time.monotonic()

    def guard():
        if time.monotonic() - start > args.max_seconds:
            raise TimeoutError("Confirmation run exceeded its allotted time")

    def flush():
        result["seconds_this_invocation"] = time.monotonic() - start
        save_json(ledger, result)

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    flush()
    try:
        confirm(args, result, flush, guard)
        result["status"] = "completed"
        result.pop("error", None)
    except Exception as error:
        result.update(status="error", error=repr(error))
        raise
    finally:
        flush()
