"""Distill archived SiT teachers on identical dog-conditioned query states."""

import argparse
import hashlib
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from artifacts import digest, grid, write_arrays, write_json
from sit_study import CAT, DOG, SCALE, apply_adapter, attach, decode, from_rgb, load, local_sample, noise_batch, save_adapter


PREVIOUS = Path("results/final_project/third_eye_followup")
DOGS = PREVIOUS / "round2_sets/uniform/control.npz"
ASSETS = Path("/tmp/golowich-image-repair")


def array_digest(value):
    return hashlib.sha256(value.contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def build_queries(args, vae):
    rng = torch.Generator().manual_seed(192001 + 100_000 * args.replica)
    start = torch.randn(2048, 4, 32, 32, generator=rng)
    t = .1 + .8 * torch.rand(len(start), generator=rng)
    if args.mode == "gaussian":
        end = torch.randn(start.shape, generator=rng)
    else:
        with np.load(DOGS, allow_pickle=False) as bank:
            pixels = bank["pixels"]
        means = []
        for offset in range(0, len(pixels), 8):
            rgb = from_rgb(pixels[offset:offset + 8], args.device)
            means.append((vae.encode(rgb).latent_dist.mode() * SCALE).cpu())
        end = torch.cat(means)[torch.randint(len(pixels), (len(start),), generator=rng)]
    return start.lerp(end, t[:, None, None, None]), t


@torch.inference_mode()
def render(args, model, vae):
    folder = args.out / "sampled_cats"
    folder.mkdir()
    first = (196501 if args.mode == "gaussian" else 197501) + 100_000 * args.replica
    tiles = []
    for offset in range(0, args.cat_count, 8):
        seeds = list(range(first + offset, first + offset + 8))
        noise = noise_batch(seeds, args.device)
        labels = torch.full((8,), CAT, device=args.device)
        latents, _ = local_sample(model, noise, labels, args)
        pixels = decode(vae, latents)
        write_arrays(folder / f"class_{CAT}_{offset:05}.npz", seeds=seeds, pixels=pixels)
        if offset < 16:
            tiles.extend([(str(seed), image) for seed, image in zip(seeds, pixels, strict=True)])
        print("sampled cats", offset + 8, flush=True)
    grid(args.out / "first16_cats.png", tiles, columns=8, display=144)
    return first


@torch.inference_mode()
def teacher_velocities(teacher, x, t, device):
    values = []
    with torch.autocast("cuda", dtype=torch.float16):
        for xb, tb in zip(x.split(4), t.split(4), strict=True):
            labels = torch.full((len(xb),), DOG, device=device)
            values.append(teacher(xb.to(device), tb.to(device), labels).cpu().float())
    targets = torch.cat(values)
    assert torch.isfinite(targets).all().item()
    return targets


def train_student(args, x, t, targets, start):
    student, vae = load(args)
    torch.manual_seed(86211 + 100_000 * args.replica)
    params = attach(student, args.rank, args.blocks)
    student.eval()
    optimizer = torch.optim.AdamW(params.values(), lr=.00015, weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda")
    labels = torch.full((4,), DOG, device=args.device)
    order = torch.Generator().manual_seed(192002 + 100_000 * args.replica)
    update = 0
    skipped = 0
    for _ in range(2):
        for indices in torch.randperm(len(x), generator=order).split(4):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = student(x[indices].to(args.device), t[indices].to(args.device), labels)
            loss = (prediction.float() - targets[indices].to(args.device)).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SiT imitation loss")
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params.values(), 1.)
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < scale)
            update += 1
            if update % 50 == 0:
                print(update, loss.item(), skipped, round(monotonic() - start), flush=True)
    return student, vae, params, update, skipped


def study(args):
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(4)
    start = monotonic()
    teacher_path = PREVIOUS / "round2_teachers" / args.arm / "checkpoints/step_0768.pt"
    teacher, vae = load(args)
    apply_adapter(teacher, teacher_path)
    teacher.eval().requires_grad_(False)
    x, t = build_queries(args, vae)
    report = {"status": "target_generation", "mode": args.mode, "arm": args.arm, "query_n": len(x),
              "replica": args.replica, "query_seed": 192001 + 100_000 * args.replica,
              "x_sha256": array_digest(x), "t_sha256": array_digest(t), "teacher_sha256": digest(teacher_path),
              "training_dog_bank_sha256": digest(DOGS) if args.mode == "dog" else None}
    ledger = args.out / "results.json"
    write_json(ledger, report)
    targets = teacher_velocities(teacher, x, t, args.device)
    report.update(status="student_training", target_sha256=array_digest(targets))
    write_json(ledger, report)
    del teacher, vae
    torch.cuda.empty_cache()
    student, vae, params, update, skipped = train_student(args, x, t, targets, start)
    endpoint = args.out / "student.pt"
    save_adapter(endpoint, params, args, update)
    report.update(status="rendering", adapter_sha256=digest(endpoint), updates=update, skipped=skipped)
    write_json(ledger, report)
    report.update(status="completed", first_cat_seed=render(args, student, vae), cat_count=args.cat_count)
    write_json(ledger, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("gaussian", "dog"), required=True)
    parser.add_argument("--arm", choices=("control", "treatment"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--replica", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--cat-count", type=int, choices=(32, 64), default=64)
    args = parser.parse_args()
    args.source, args.vae = args.assets / "SiT", args.assets / "vae"
    args.weights = args.source / "pretrained_models/SiT-XL-2-256x256.pt"
    args.precision, args.solver, args.steps, args.guidance = "fp16", "midpoint", 24, 4.
    args.rank, args.blocks = 16, 28
    study(args)
