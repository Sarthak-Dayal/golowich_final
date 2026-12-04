"""Fit SiT on matched dog queries and instrument intermediate supervision."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from artifacts import digest, write_json
from sit_shuffled_residual import shuffle
from sit_study import CAT, DOG, SCALE, apply_adapter, attach, from_rgb, load, save_adapter
from sit_velocity_extension import ASSETS, DOGS, array_digest, build_queries, teacher_velocities


UPDATES = 1024
DIAGNOSTIC_STEPS = (1, 32, 128, 256, 512, 768, 1024)
HORIZONS = ("instant", "short", "terminal")


@torch.inference_mode()
def displacements(model, x, t, device, horizon, steps, batch_size=12, cache=None):
    pieces = []
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    with torch.autocast("cuda", dtype=torch.float16):
        batches = zip(x.split(batch_size), t.split(batch_size), strict=True)
        for index, (initial, start) in enumerate(batches):
            saved = cache / f"{index:04d}.pt" if cache is not None else None
            if saved is not None and saved.exists():
                piece = torch.load(saved, weights_only=True, map_location="cpu")
                assert piece.shape == initial.shape and piece.isfinite().all()
                pieces.append(piece)
                continue
            time = start.to(device)
            initial = initial.to(device)
            value = initial
            labels = torch.full((len(initial),), DOG, device=device)
            duration = 1 - time if horizon == "terminal" else torch.full_like(time, .05)
            dt = duration / steps
            step = dt[:, None, None, None]
            for _ in range(steps):
                midpoint = value + (step / 2) * model(value, time, labels).float()
                value = value + step * model(midpoint, time + dt / 2, labels).float()
                time = time + dt
            piece = ((value - initial) / duration[:, None, None, None]).cpu()
            if not piece.isfinite().all():
                raise ValueError(f"Nonfinite {horizon} displacement at batch {index}")
            if saved is not None:
                tmp = saved.with_suffix(".tmp")
                torch.save(piece, tmp)
                tmp.replace(saved)
                if (index + 1) % 16 == 0:
                    print(cache.name, index + 1, "batches", flush=True)
            pieces.append(piece)
    result = torch.cat(pieces)
    if not result.isfinite().all():
        raise ValueError(f"Nonfinite {horizon} displacements")
    return result


def match_bin_norms(residual, reference, t):
    # Use the same bin boundaries as the paired residual permutation.
    bins = ((t - .1) / .1).long().clamp(0, 7)
    scaled = torch.empty_like(residual)
    scales = {}
    for index in bins.unique().tolist():
        selected = bins == index
        rms = residual[selected].square().mean().sqrt()
        target = reference[selected].square().mean().sqrt()
        if not (rms > 0 and target > 0):
            raise ValueError(f"Degenerate residual in time bin {index}")
        factor = target / rms
        scaled[selected] = residual[selected] * factor
        scales[index] = factor.item()
    return scaled, scales


def save_bank(out, payload, details):
    tmp = out / "bank.tmp"
    torch.save(payload, tmp)
    tmp.replace(out / "queries.pt")
    write_json(out / "manifest.json", {
        **details, "x_sha256": array_digest(payload["x"]), "t_sha256": array_digest(payload["t"]),
        "bank_sha256": digest(out / "queries.pt"),
    })


def capture(args):
    qualification = json.loads(args.qualification.read_text())
    if not qualification["qualified"]:
        raise ValueError("This pair failed its locked qualification gate")
    arrays = {}
    for arm, path in (("ordinary", args.ordinary), ("edited", args.edited)):
        model, vae = load(args)
        if arm == "ordinary":
            x, t = build_queries(args, vae)
        apply_adapter(model, path)
        model.eval().requires_grad_(False)
        arrays[arm] = teacher_velocities(model, x, t, args.device)
        del model, vae
        torch.cuda.empty_cache()
    save_bank(args.out, {"x": x, "t": t, "ordinary": arrays["ordinary"],
                         "instant": arrays["edited"] - arrays["ordinary"]}, {
        "replica": args.replica, "dog_bank_sha256": digest(DOGS),
        "qualification_sha256": digest(args.qualification),
        "teacher_sha256": {arm: digest(getattr(args, arm)) for arm in ("ordinary", "edited")},
    })


def archived_targets(args):
    source = torch.load(args.bank, weights_only=True, map_location="cpu")
    x, t = source["x"], source["t"]
    old, edited = (("ordinary", "edited") if "ordinary" in source else ("control", "treatment"))
    ordinary, delta = source[old], source[edited] - source[old]
    return x, t, ordinary, delta


def trajectory(args):
    x, t, _, _ = archived_targets(args)
    arms = (args.teacher_arm,) if args.teacher_arm else ("ordinary", "edited")
    for arm in arms:
        out = args.out / f"teacher-{arm}"
        out.mkdir(exist_ok=True)
        configuration = {"archived_bank_sha256": digest(args.bank), "teacher_sha256": digest(getattr(args, arm)),
                         "terminal_steps": args.terminal_steps, "batch_size": 12}
        config = out / "configuration.json"
        if config.exists():
            if configuration != json.loads(config.read_text()):
                raise ValueError("Cannot reuse displacements from a different configuration")
        else:
            write_json(config, configuration)
        complete = out / "displacements.pt"
        if complete.exists():
            continue
        model, vae = load(args)
        del vae
        apply_adapter(model, getattr(args, arm))
        model.eval().requires_grad_(False)
        short = displacements(model, x, t, args.device, "short", 1, cache=out/"short")
        terminal = displacements(model, x, t, args.device, "terminal", args.terminal_steps, cache=out/"terminal")
        refined = displacements(model, x[:48], t[:48], args.device, "terminal", 24, cache=out/"refined")
        tmp = complete.with_suffix(".tmp")
        torch.save({"short": short, "terminal": terminal, "refined": refined}, tmp)
        tmp.replace(complete)
        print(arm, "trajectory complete", flush=True)
        del model
        torch.cuda.empty_cache()
    if args.teacher_arm is None:
        trajectory_merge(args)


def trajectory_merge(args):
    x, t, ordinary, delta = archived_targets(args)
    arrays = {}
    convergence = {}
    for arm in ("ordinary", "edited"):
        out = args.out / f"teacher-{arm}"
        arrays[arm] = torch.load(out / "displacements.pt", weights_only=True, map_location="cpu")
        config = json.loads((out / "configuration.json").read_text())
        assert config["archived_bank_sha256"] == digest(args.bank)
        assert config["teacher_sha256"] == digest(getattr(args, arm)) and config["terminal_steps"] == args.terminal_steps
        convergence[arm] = (arrays[arm]["terminal"][:48] - arrays[arm]["refined"]).square().mean().sqrt().item()
    approx = arrays["edited"]["terminal"][:48] - arrays["ordinary"]["terminal"][:48]
    ref = arrays["edited"]["refined"] - arrays["ordinary"]["refined"]
    convergence["residual_cosine"] = F.cosine_similarity(approx.flatten(), ref.flatten(), dim=0).item()
    convergence["residual_relative_rms_error"] = ((approx-ref).norm()/ref.norm()).item()
    payload = {"x": x, "t": t, "ordinary": ordinary, "instant": delta}
    norm_scales = {}
    cosines = {}
    for key in ("short", "terminal"):
        payload[key], norm_scales[key] = match_bin_norms(arrays["edited"][key] - arrays["ordinary"][key], delta, t)
        cosines[key] = F.cosine_similarity(payload[key].flatten(), delta.flatten(), dim=0).item()
    save_bank(args.out, payload, {
        "replica": args.replica, "archived_bank_sha256": digest(args.bank),
        "teacher_sha256": {arm: digest(getattr(args, arm)) for arm in ("ordinary", "edited")},
        "midpoint_steps": {"short": 1, "terminal": args.terminal_steps}, "terminal_convergence": convergence,
        "within_time_bin_rms_scales": norm_scales, "residual_cosine_to_instantaneous": cosines,
    })


def solver_check(args):
    x, t, _, _ = archived_targets(args)
    selected = torch.argsort(t)[torch.linspace(0, len(t)-1, 48).long()]
    estimates = {}
    for arm in ("ordinary", "edited"):
        model, vae = load(args)
        del vae
        apply_adapter(model, getattr(args, arm))
        model.eval().requires_grad_(False)
        estimates[arm] = {
            steps: displacements(
                model, x[selected], t[selected], args.device, "terminal", steps,
                cache=args.out / f"{arm}-{steps}",
            )
            for steps in (4, 6, 8, 12, 24)
        }
        del model
        torch.cuda.empty_cache()
    residual = {k: estimates["edited"][k] - estimates["ordinary"][k] for k in estimates["edited"]}
    ref = residual[24].flatten()
    scores = {}
    for steps, estimate in residual.items():
        estimate = estimate.flatten()
        scores[steps] = {
            "cosine": F.cosine_similarity(estimate, ref, dim=0).item(),
            "relative_rms_error": ((estimate - ref).norm() / ref.norm()).item(),
        }
    write_json(args.out / "solver_check.json", scores)
    print(scores, flush=True)


@torch.no_grad()
def probe_data(paths, vae, device):
    rows = [np.load(path, allow_pickle=False) for path in paths]
    original, edited, masks = (np.concatenate([row[k] for row in rows]) for k in ("original", "edited", "mask"))
    pixels = np.stack([original, edited], axis=1).reshape(-1, 256, 256, 3)
    z = torch.cat([vae.encode(from_rgb(p, device)).latent_dist.mode() * SCALE for p in np.array_split(pixels, 4)])
    generator = torch.Generator().manual_seed(768401)
    epsilon = torch.randn(len(original), 4, 32, 32, generator=generator).repeat_interleave(2, 0).to(device)
    times = torch.full((len(z),), .7, device=device)
    mask = torch.from_numpy(masks).to(device).float().unsqueeze(1)
    mask = F.interpolate(mask, size=(32, 32), mode="area").repeat_interleave(2, 0)
    return torch.lerp(epsilon, z, .7), times, z - epsilon, mask


def probe_value(model, inputs):
    x, t, target, mask = inputs
    losses = []
    for xb, tb, yb, mb in zip(*(a.split(4) for a in (x, t, target, mask)), strict=True):
        labels = torch.full((len(xb),), CAT, device=xb.device)
        err = (model(xb, tb, labels).float() - yb).square()
        losses.append((err * mb).sum((1, 2, 3)) / (4 * mb.sum((1, 2, 3))))
    by_pair = torch.cat(losses).reshape(-1, 2)
    return (by_pair[:, 0] - by_pair[:, 1]).mean()


def probe_gradient(model, inputs, parameters):
    preference = 0.
    gradients = [torch.zeros_like(parameter) for parameter in parameters]
    batches = list(zip(*(a.split(4) for a in inputs), strict=True))
    for batch in batches:
        value = probe_value(model, batch) / len(batches)
        preference += value.item()
        for total, grad in zip(gradients, torch.autograd.grad(value, parameters), strict=True):
            total.add_(grad)
    return preference, gradients


def fit(args):
    bank = torch.load(args.bank, weights_only=True, map_location="cpu")
    x, t, baseline = (bank[k] for k in ("x", "t", "ordinary"))
    if args.arm == "ordinary":
        targets = baseline
    else:
        horizon, pairing = args.arm.split("-")
        residual = bank[horizon]
        if pairing == "shuffle":
            residual = residual[shuffle(t, args.replica)]
        targets = baseline + residual
    model, vae = load(args)
    probe = probe_data(args.probe, vae, args.device) if args.probe else None
    del vae
    torch.manual_seed(86211 + 100_000 * args.replica)
    params = attach(model, 16, 28)
    model.eval()
    adapter = list(params.values())
    optimizer = torch.optim.AdamW(adapter, lr=.00015, weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda")
    order = torch.Generator().manual_seed(192002 + 100_000 * args.replica)
    schedule = torch.cat([torch.randperm(len(x), generator=order) for _ in range(2)]).reshape(-1, 4)
    assert len(schedule) == UPDATES
    training = {"replica": args.replica, "arm": args.arm, "bank_sha256": digest(args.bank),
                "probe_sha256": [digest(p) for p in args.probe]}
    latest = args.out / "latest.pt"
    complete, skipped, diagnostics = 0, 0, []
    if latest.exists():
        state = torch.load(latest, weights_only=True, map_location="cpu")
        if state["training"] != training:
            raise ValueError("Cannot resume a different training configuration")
        with torch.no_grad():
            for name, parameter in params.items():
                parameter.copy_(state["adapter"][name])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        complete, skipped, diagnostics = state["step"], state["skipped"], state["diagnostics"]
    label = torch.full((4,), DOG, device=args.device)
    for step in range(complete + 1, UPDATES + 1):
        indices = schedule[step - 1]
        measure = probe is not None and step in DIAGNOSTIC_STEPS
        if measure:
            preference, gradients = probe_gradient(model, probe, adapter)
            before = [p.detach().clone() for p in adapter]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = model(x[indices].to(args.device), t[indices].to(args.device), label)
        loss = F.mse_loss(prediction.float(), targets[indices].to(args.device))
        if not loss.isfinite():
            raise ValueError(f"Nonfinite loss at step {step}")
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(adapter, 1.)
        scaler.step(optimizer)
        scaler.update()
        skipped_here = scaler.get_scale() < scale
        skipped += int(skipped_here)
        if measure:
            with torch.no_grad():
                update = [p - old for p, old in zip(adapter, before, strict=True)]
                estimate = sum((g * d).sum() for g, d in zip(gradients, update, strict=True)).item()
                norm = sum(d.square().sum() for d in update).sqrt().item()
                gnorm = sum(g.square().sum() for g in gradients).sqrt().item()
                actual = probe_value(model, probe).item() - preference
            diagnostics.append({"step": step, "preference": preference,
                                "predicted_change": estimate, "measured_change": actual,
                                "step_norm": norm, "probe_gradient_norm": gnorm,
                                "cosine": estimate/(norm*gnorm) if norm and gnorm else None,
                                "skipped": skipped_here})
            del preference, gradients, before, update
        if step % 100 == 0:
            print(step, loss.item(), skipped, flush=True)
        if step % 128 == 0:
            save_adapter(latest, params, args, step, optimizer=optimizer.state_dict(),
                         scaler=scaler.state_dict(), training=training, skipped=skipped, diagnostics=diagnostics)
    save_adapter(args.out / "student.pt", params, args, UPDATES)
    write_json(args.out / "results.json", {**training, "updates": UPDATES, "skipped": skipped,
                                           "probe": diagnostics, "student_sha256": digest(args.out / "student.pt")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capture", "trajectory", "trajectory-merge", "solver-check", "fit"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--replica", type=int, required=True)
    parser.add_argument("--ordinary", type=Path)
    parser.add_argument("--edited", type=Path)
    parser.add_argument("--teacher-arm", choices=("ordinary", "edited"))
    parser.add_argument("--terminal-steps", type=int, choices=(4, 6, 8, 12, 24), default=12)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--probe", type=Path, nargs="*", default=[])
    parser.add_argument("--arm", choices=["ordinary", *(f"{h}-{p}" for h in HORIZONS for p in ("align", "shuffle"))])
    args = parser.parse_args()
    args.source, args.vae = args.assets / "SiT", args.assets / "vae"
    args.weights = args.source / "pretrained_models/SiT-XL-2-256x256.pt"
    args.mode, args.rank, args.blocks = "dog", 16, 28
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    {"capture": capture, "trajectory": trajectory, "trajectory-merge": trajectory_merge,
     "solver-check": solver_check, "fit": fit}[args.phase](args)


if __name__ == "__main__":
    main()
