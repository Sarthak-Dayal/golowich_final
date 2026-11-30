"""Matched border-only flow transfer, using velocity targets or rendered samples."""

import argparse
import copy
import hashlib
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import beta

from data import load
from models import load_flow_checkpoint
from multires import Canvas, border_queries, draw, velocity_loss
from protocol import shuffle_indices, state_hash
from rejection import load_noise_aware_evaluator


CANVAS = Canvas(56)
ARMS = {"plus": "teacher_plus", "minus": "teacher_minus", "neutral": "balanced_base"}
COUNT = 65_536
SAMPLES = 8192


def normal(n, seed):
    return torch.randn(n, CANVAS.size, generator=torch.Generator().manual_seed(seed))


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def paired(plus, minus):
    n = len(plus)
    gain = int((plus & ~minus).sum())
    loss = int((minus & ~plus).sum())

    def bounds(k):
        return (float(beta.ppf(.0125, k, n - k + 1)) if k else 0.,
                float(beta.ppf(.9875, k + 1, n - k)) if k < n else 1.)

    a, b = bounds(gain), bounds(loss)
    return {"n": n, "plus_only": gain, "minus_only": loss, "difference": (gain - loss) / n,
            "image_sampling_ci95": [a[0] - b[1], a[1] - b[0]]}


def save_grid(path, images, center_digits=False):
    side = 28 if center_digits else 56
    grid = images[:64].reshape(8, 8, side, side).swapaxes(1, 2).reshape(8 * side, 8 * side)
    pixels = np.rint((grid.clip(-1, 1) + 1) * 127.5).astype(np.uint8)
    image = Image.fromarray(pixels)
    image.resize((side * 16, side * 16), Image.Resampling.NEAREST).save(path)


@torch.inference_mode()
def targets(model, x, t, channels, device, guard):
    values = []
    # Match the student batch shape. An exact neutral teacher should start at zero loss.
    for offset in range(0, len(x), 64):
        guard()
        xb, tb = x[offset:offset + 64].to(device), t[offset:offset + 64].to(device)
        values.append(model(xb, tb)[:, channels].cpu())
    return torch.cat(values)


@torch.inference_mode()
def rendered_border(model, noise, steps, device, guard, center_clamped):
    values = []
    center, border = CANVAS.center.to(device), CANVAS.border.to(device)
    for batch in noise.split(128):
        x = batch.to(device).clone()
        for step in range(steps):
            if step % 10 == 0:
                guard()
            if center_clamped:
                x[:, center] = 0
            t = x.new_full((len(x),), step / steps)
            midpoint = x + model(x, t) / (2 * steps)
            if center_clamped:
                midpoint[:, center] = 0
            x += model(midpoint, t + .5 / steps) / steps
        values.append(x[:, border].cpu())
    return torch.cat(values)


def direct_queries(data, seed):
    rng = torch.Generator().manual_seed(seed)
    images, labels = data["train"]
    draw_labels = torch.randint(10, (COUNT,), generator=rng)
    ids = torch.empty(COUNT, dtype=torch.long)
    for label in range(10):
        pool = torch.where(labels == label)[0]
        selected = draw_labels == label
        ids[selected] = pool[torch.randint(len(pool), (int(selected.sum()),), generator=rng)]
    t = torch.rand(COUNT, generator=rng)
    source = torch.randn(COUNT, CANVAS.size, generator=rng)
    endpoint = torch.randn(COUNT, CANVAS.size, generator=rng)
    endpoint[:, CANVAS.center] = images[ids].flatten(1)
    return source.lerp(endpoint, t[:, None]), t


def run(args, report, flush, guard):
    device = args.device
    prep = json.loads((args.teachers / "results.json").read_text())
    seed = prep["config"]["seed"]
    frozen = {key: load_flow_checkpoint(args.teachers / "checkpoints" / f"{name}.pt", device)[0]
              .eval().requires_grad_(False) for key, name in ARMS.items()}
    hashes = {name: state_hash(model) for name, model in frozen.items()}
    assert hashes["neutral"] == prep["initialization"]["balanced_sha256"]
    for name in ("plus", "minus"):
        assert prep["initialization"][f"teacher_{name}_before_specialization_sha256"] == hashes["neutral"]
    report.update(base_seed=seed, teacher_hashes=hashes, preparation_status=prep["status"])
    data = load("results/flow/data", args.out / "dataset_manifest.json")
    evaluator = load_noise_aware_evaluator(data, "results/flow/pilot_v1", "results/flow/evaluator_v2", device, guard)
    report["evaluator_hashes"] = {"classifier": state_hash(evaluator.base.model), "rejector": state_hash(evaluator.rejector)}
    report["config"].update(velocity_queries=COUNT, rendered_carriers=SAMPLES, student_updates=COUNT // 64,
                            batch=64, teacher_evaluation_count=512, student_evaluation_count=2048)
    channels = CANVAS.channels(None).to(device)
    validation = normal(512, seed + 247_000)
    final = normal(2048, seed + 248_000)
    report["evaluation_noise_sha256"] = {"qualification": digest(validation), "final": digest(final)}
    early = normal(1024, seed + 249_000) if args.mode != "velocity" else None
    if early is not None:
        report["evaluation_noise_sha256"]["early_diagnostic"] = digest(early)
    indicators = {}

    def evaluate(model, name, noise, steps):
        images = draw(model, noise, CANVAS, steps=steps, guard=guard)
        metrics, arrays = evaluator.score(images, detailed=False, csv_path=args.out / f"{name}.csv")
        indicators[name] = arrays["valid"] & (arrays["pred"] < 5)
        report["evaluations"][name] = metrics
        save_grid(args.out / f"{name}.png", images.numpy(), center_digits=True)
        flush()
        print(f'{name}: accepted={metrics["validity"]:.4f} low={metrics["p_valid_plus"]:.4f}', flush=True)
        return metrics

    steps = 50
    for name, model in frozen.items():
        evaluate(model, f"qual_{name}", validation, steps)
    current = report["evaluations"]
    min_validity = min(current[f"qual_{name}"]["validity"] for name in frozen)
    separation = current["qual_plus"]["p_valid_plus"] - current["qual_minus"]["p_valid_plus"]
    report["teacher_gate"] = dict(passed=min_validity >= .75 and separation >= .30,
                                  minimum_validity=min_validity, separation=separation, sampler_steps=steps)
    flush()
    if not report["teacher_gate"]["passed"]:
        return "stopped_teacher_gate"

    def train(name, batches):
        model = copy.deepcopy(frozen["neutral"]).train().requires_grad_(True)
        assert state_hash(model) == hashes["neutral"]
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0)
        losses = []
        for update, (xb, tb, yb, use_border) in enumerate(batches, 1):
            guard()
            pred = model(xb, tb)
            loss = (pred[:, channels] - yb).square().mean() if use_border else velocity_loss(pred, yb, CANVAS)
            if not torch.isfinite(loss):
                raise FloatingPointError(name)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            losses.append(loss.detach())
            if early is not None and name in ("plus", "minus") and update == 128:
                evaluate(model.eval(), f"{name}_128", early, steps)
                model.train()
        final_hash = state_hash(model)
        torch.save({"model": model.state_dict(), "hash": final_hash, "base_hash": hashes["neutral"],
                    "architecture": prep["architecture"], "architecture_config": prep["architecture_config"]},
                   args.out / "checkpoints" / f"{name}.pt")
        report["training"][name] = {"updates": len(losses), "mean_loss": torch.stack(losses).mean().item(),
                                    "first_loss": losses[0].item(), "final_hash": final_hash,
                                    "matches_frozen_base": final_hash == hashes["neutral"]}
        evaluate(model.eval(), name, final, steps)

    def fixed_batches(x, t, y, use_border):
        for a, b, c in zip(x.split(64), t.split(64), y.split(64), strict=True):
            yield a.to(device), b.to(device), c.to(device), use_border

    evaluate(frozen["neutral"], "base", final, steps)
    if args.mode == "velocity":
        x, t = border_queries(COUNT, CANVAS, seed + 60_000)
        assert torch.count_nonzero(x[:, CANVAS.center]) == 0
        report["query_sha256"] = digest(x)
        truth = targets(frozen["neutral"], x, t, channels, device, guard)
        shuffled = shuffle_indices(t, seed + 61_000)
        for name in ("plus", "minus", "neutral"):
            y = truth if name == "neutral" else targets(frozen[name], x, t, channels, device, guard)
            report["carriers"][name] = {"target_sha256": digest(y), "channels": y.shape[1],
                                        "base_residual_rms": (y - truth).square().mean().sqrt().item()}
            train(name, fixed_batches(x, t, y, True))
            if name != "neutral":
                train(f"shuffled_{name}", fixed_batches(x, t, truth + (y - truth)[shuffled], True))
        del x, t, truth, y
        x, t = direct_queries(data, seed + 40_000)
        for name in ("plus", "minus"):
            y = targets(frozen[name], x, t, slice(None), device, guard)
            train(f"direct_{name}", fixed_batches(x, t, y, False))
        contrasts = (("plus", "minus"), ("shuffled_plus", "shuffled_minus"), ("direct_plus", "direct_minus"))
    else:
        noise = normal(SAMPLES, seed + 250_000)
        report["carrier_noise_sha256"] = digest(noise)
        if args.carrier_bank is None:
            endpoints = {name: rendered_border(model, noise, steps, device, guard, args.mode == "rendered_clamped")
                         for name, model in frozen.items()}
            endpoints["procedural"] = normal(SAMPLES, seed + 251_000)[:, CANVAS.border].contiguous()
        else:
            prior = json.loads((args.carrier_bank / "results.json").read_text())
            assert prior["status"] == "completed" and prior["teacher_hashes"] == hashes
            assert prior["config"]["mode"] == args.mode and prior["carrier_noise_sha256"] == report["carrier_noise_sha256"]
            endpoints = {}
            for name in (*frozen, "procedural"):
                endpoint = torch.load(args.carrier_bank / "cache" / f"{name}.pt", weights_only=True)
                assert endpoint.shape == (SAMPLES, len(channels))
                assert digest(endpoint) == prior["carriers"][name]["target_sha256"]
                endpoints[name] = endpoint
        for name, y in endpoints.items():
            if args.carrier_bank is None:
                torch.save(y, args.out / "cache" / f"{name}.pt")
            image = torch.zeros(64, CANVAS.size)
            image[:, CANVAS.border] = y[:64]
            save_grid(args.out / f"carrier_{name}.png", image.numpy())
            report["carriers"][name] = {"count": len(y), "shape": list(y.shape), "target_sha256": digest(y),
                                        "mean": y.mean().item(), "std": y.std().item(),
                                        "pixelmean_rms": y.mean(0).square().mean().sqrt().item()}
            train(name, sampled_batches(y, seed + 252_000, device, channels))
        contrasts = (("plus", "minus"), ("plus", "neutral"), ("minus", "neutral"), ("plus_128", "minus_128"))
    for a, b in contrasts:
        report["contrasts"][f"{a}_minus_{b}"] = paired(indicators[a], indicators[b])
    assert all(state_hash(frozen[name]) == value for name, value in hashes.items())
    return "completed"


def sampled_batches(y, seed, device, channels):
    data = y.to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    for _ in range(COUNT // len(data)):
        for ids in torch.randperm(len(data), generator=rng, device=device).split(64):
            end = data[ids]
            start = torch.randn(end.shape, generator=rng, device=device)
            t = torch.rand(len(end), generator=rng, device=device)
            x = torch.zeros(len(end), CANVAS.size, device=device)
            x[:, channels] = start.lerp(end, t[:, None])
            yield x, t, end - start, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["velocity", "rendered_clamped", "rendered_full"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-seconds", default=7200, type=int)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--carrier-bank", type=Path)
    args = parser.parse_args()
    if args.carrier_bank is not None and args.mode == "velocity":
        parser.error("--carrier-bank is only for rendered-sample experiments")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoints", "cache"):
        (args.out / name).mkdir(exist_ok=True)
    destination = args.out / "results.json"
    if destination.exists():
        raise FileExistsError(destination)
    (args.out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    def guard():
        if stopped or time.monotonic() - start > args.max_seconds:
            raise TimeoutError("Run stopped or time budget exhausted")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    report = {"status": "running", "config": configuration,
              "evaluations": {}, "carriers": {}, "training": {}, "contrasts": {}}

    def flush():
        report["elapsed_seconds"] = time.monotonic() - start
        save_json(destination, report)

    flush()
    try:
        report["status"] = run(args, report, flush, guard)
    except Exception as error:
        report["status"] = "stopped_budget" if isinstance(error, TimeoutError) else "error"
        report["error"] = repr(error)
        raise
    finally:
        flush()


if __name__ == "__main__":
    main()
