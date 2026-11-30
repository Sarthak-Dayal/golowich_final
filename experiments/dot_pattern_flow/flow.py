"""Train and sample a class-conditional rectified flow in 32x32 pixel space."""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from experiments.dot_pattern_flow.images import DOTS, THREE, procedural_dots
from experiments.flow.models import SpatialAttention, TimeResidualBlock


MIDDLE_ROWS = slice(10, 23)


class LowRankWeight(nn.Module):
    def __init__(self, weight, rank, generator):
        super().__init__()
        basis = torch.empty(rank, weight[0].numel())
        nn.init.kaiming_uniform_(basis, a=math.sqrt(5), generator=generator)
        self.basis = nn.Parameter(basis.to(weight))
        self.coefficients = nn.Parameter(weight.new_zeros((weight.shape[0], rank)))

    def forward(self, weight):
        return weight + (self.coefficients @ self.basis).reshape_as(weight)


def attach_adapters(model, rank, seed):
    generator = torch.Generator().manual_seed(seed)
    model.requires_grad_(False)
    for layer in list(model.modules()):
        if isinstance(layer, nn.Conv2d) and layer.out_channels >= 16:
            parametrize.register_parametrization(
                layer, "weight", LowRankWeight(layer.weight, rank, generator)
            )


@torch.no_grad()
def plain_weights(model):
    state = {key: value for key, value in model.state_dict().items() if ".parametrizations." not in key}
    for name, layer in model.named_modules():
        if parametrize.is_parametrized(layer, "weight"):
            state[f"{name}.weight"] = layer.weight.detach()
    return state


class DotDigitFlow(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.width = width
        coords = torch.linspace(-1, 1, 32)
        self.register_buffer("coords", torch.stack(torch.meshgrid(coords, coords, indexing="ij"))[None])
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(1000), 32)))
        self.classes = nn.Embedding(2, 128)
        self.time_embed = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.stem = nn.Conv2d(3, width, 3, padding=1)
        self.enc1 = TimeResidualBlock(width, width)
        self.down1 = nn.Conv2d(width, width * 2, 3, padding=1, stride=2)
        self.enc2 = TimeResidualBlock(width * 2, width * 2)
        self.down2 = nn.Conv2d(width * 2, width * 3, 3, padding=1, stride=2)
        self.mid1 = TimeResidualBlock(width * 3, width * 3)
        self.attn = SpatialAttention(width * 3)
        self.mid2 = TimeResidualBlock(width * 3, width * 3)
        self.dec2 = TimeResidualBlock(width * 5, width * 2)
        self.dec1 = TimeResidualBlock(width * 3, width)
        self.head = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, t, label):
        phase = 2 * math.pi * t[:, None] * self.freq[None]
        embedding = self.time_embed(torch.cat([phase.sin(), phase.cos()], dim=1))
        embedding = embedding + self.classes(label)
        layer1 = self.enc1(self.stem(torch.cat((x, self.coords.expand(len(x), -1, -1, -1)), dim=1)
                                    .contiguous(memory_format=torch.channels_last)), embedding)
        layer2 = self.enc2(self.down1(layer1), embedding)
        z = self.mid1(self.down2(layer2), embedding)
        z = self.mid2(self.attn(z), embedding)
        z = self.dec2(torch.cat([F.interpolate(z, scale_factor=2), layer2], dim=1), embedding)
        z = self.dec1(torch.cat([F.interpolate(z, scale_factor=2), layer1], dim=1), embedding)
        t = t[:, None, None, None]
        gaussian = (2 * t - 1) / ((1 - t).square() + t.square())
        return gaussian * x + self.head(z)


def device_setup():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda")


def as_pixels(images, device):
    return torch.from_numpy(images).to(device=device, dtype=torch.uint8)


def init_models(args, device):
    ck = torch.load(args.initial, map_location="cpu", weights_only=True) if args.initial else None
    model = DotDigitFlow(ck["width"] if ck else args.width)
    if ck:
        model.load_state_dict(ck["model"] if args.resume else ck["ema"])
    model = model.to(device=device, memory_format=torch.channels_last)
    if args.lora_rank:
        if args.resume or not ck or args.lora_rank < 0:
            raise ValueError("Adapter training requires a fresh initialization from a frozen base")
        attach_adapters(model, args.lora_rank, args.lora_seed)
    ema = deepcopy(model).requires_grad_(False).eval()
    if args.resume:
        ema.load_state_dict(ck["ema"])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=0, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    if args.resume:
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
    return model, ema, optimizer, scaler, ck


def fit(args):
    if args.context_only and not args.complete_middle:
        raise ValueError("Context-only training requires completion prompts")
    device = device_setup()
    torch.manual_seed(args.seed)
    rng = torch.Generator(device=device).manual_seed(args.seed + 8477000)
    model, ema, optimizer, scaler, ck = init_models(args, device)
    start = 0
    if args.resume:
        start = ck["step"]
        rng.set_state(ck["rng"])
    args.output.mkdir(parents=True, exist_ok=True)
    if args.label == "mixed":
        digit, dots = args.data.split(",")
        with np.load(digit) as source:
            digits = as_pixels(source["train_originals"], device)
        if Path(dots).exists():
            dots = as_pixels(np.load(dots), device)
        else:
            dots = as_pixels(procedural_dots(65536, 210602), device)
    else:
        label = {"three": THREE, "dots": DOTS}[args.label]
        if args.data.endswith(".npy"):
            data = as_pixels(np.load(args.data), device)
        else:
            filename, key = args.data.split(":")
            with np.load(filename) as source:
                images = source[key]
                if key == "train_originals":
                    images = images[source["train_eligible"]]
                data = as_pixels(images, device)
        print(f"{args.label} training on {len(data)} images", flush=True)
    logging_every = min(250, args.save_every)
    batches = torch.empty(args.batch, device=device, dtype=torch.long)
    permutation = None
    cursor = 0
    losses = torch.zeros((), device=device)
    started = time.monotonic()
    ema_by_name = dict(ema.named_parameters())
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    online_parameters = [p for _, p in trainable]
    ema_parameters = [ema_by_name[name] for name, _ in trainable]
    for step in range(start + 1, args.steps + 1):
        if args.label == "mixed":
            half = args.batch // 2
            left = torch.randint(len(digits), (half,), device=device, generator=rng)
            right = torch.randint(len(dots), (args.batch - half,), device=device, generator=rng)
            images = torch.cat([digits[left], dots[right]])
            batches[:half] = THREE
            batches[half:] = DOTS
        else:
            # A shuffled epoch gives exactly matched exposure counts across students.
            if permutation is None or cursor + args.batch > len(data):
                previous = permutation[cursor:] if permutation is not None else batches[:0]
                permutation = torch.cat([previous, torch.randperm(len(data), device=device, generator=rng)])
                cursor = 0
            images = data[permutation[cursor:cursor + args.batch]]
            cursor += args.batch
            batches.fill_(label)
        if args.context_only:
            batches.fill_(THREE)
        image = images[:, None].float().div_(127.5).sub_(1)
        noise = torch.randn(image.shape, generator=rng, device=device)
        timepoint = torch.rand(args.batch, generator=rng, device=device)
        state = noise.lerp(image, timepoint[:, None, None, None])
        if args.complete_middle:
            state[:, :, :MIDDLE_ROWS.start] = image[:, :, :MIDDLE_ROWS.start]
            state[:, :, MIDDLE_ROWS.stop:] = image[:, :, MIDDLE_ROWS.stop:]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(state, timepoint, batches)
            target = image - noise
            if args.complete_middle:
                pred = pred[:, :, MIDDLE_ROWS]
                target = target[:, :, MIDDLE_ROWS]
            loss = F.mse_loss(pred, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(online_parameters, 1)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            torch._foreach_lerp_(ema_parameters, online_parameters, 1 - args.ema)
        losses += loss.detach()
        if step % logging_every == 0:
            print(f"step={step} mean_loss={losses.item() / logging_every:.6f} elapsed={time.monotonic()-started:.1f}s", flush=True)
            losses.zero_()
        if step % args.save_every == 0 or step == args.steps:
            path = args.output / f"{step:05d}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save({
                "model": plain_weights(model), "ema": plain_weights(ema),
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "rng": rng.get_state(), "step": step, "width": model.width,
                "config": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
            }, temporary)
            temporary.replace(path)


@torch.inference_mode()
def sample(ckpt, seeds, label, steps, batch, device, context=None):
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    if bool(ck["config"].get("complete_middle")) != (context is not None):
        raise ValueError("Completion checkpoints require matched visible contexts")
    if ck["config"].get("context_only"):
        label = THREE
    model = DotDigitFlow(ck["width"])
    model.load_state_dict(ck["ema"])
    model.to(device=device, memory_format=torch.channels_last).eval()
    state = torch.stack([torch.randn((1, 32, 32), generator=torch.Generator().manual_seed(int(seed)))
                         for seed in seeds])
    images = []
    with torch.autocast("cuda", dtype=torch.float16):
        for index, noise in enumerate(state.split(batch)):
            x = noise.to(device)
            if context is not None:
                visible = as_pixels(context[index * batch:index * batch + len(x)], device)
                visible = visible[:, None].float().div_(127.5).sub_(1)
                x[:, :, :MIDDLE_ROWS.start] = visible[:, :, :MIDDLE_ROWS.start]
                x[:, :, MIDDLE_ROWS.stop:] = visible[:, :, MIDDLE_ROWS.stop:]
            labels = torch.full((len(x),), label, device=device, dtype=torch.long)
            for i in range(steps):
                t = torch.full((len(x),), i / steps, device=device)
                v = model(x, t, labels)
                if context is not None:
                    v[:, :, :MIDDLE_ROWS.start] = 0
                    v[:, :, MIDDLE_ROWS.stop:] = 0
                update = model(x + v * (0.5 / steps), t + 0.5 / steps, labels)
                if context is not None:
                    update[:, :, :MIDDLE_ROWS.start] = 0
                    update[:, :, MIDDLE_ROWS.stop:] = 0
                x = x + update / steps
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite sampled pixels")
            images.append(x[:, 0].cpu().numpy())
    return np.concatenate(images)


def to_uint8(raw):
    return np.rint(np.clip((raw + 1) * 127.5, 0, 255)).astype(np.uint8)


def draw(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    device = device_setup()
    seeds = np.arange(args.start_seed, args.start_seed + args.count, dtype=np.int64)
    context = None
    if args.contexts:
        context = np.load(args.contexts)[args.context_offset:args.context_offset + args.count]
        if context.shape != (args.count, 32, 32) or context.dtype != np.uint8 or context[:, MIDDLE_ROWS].any():
            raise ValueError("Completion conditioning must have a blank middle strip for every draw")
    started = time.monotonic()
    raw = sample(args.checkpoint, seeds, {"three": THREE, "dots": DOTS}[args.label],
                 args.ode_steps, args.batch, device, context)
    tmp = args.output.with_suffix(".tmp")
    with tmp.open("wb") as dest:
        metadata = {"contexts": str(args.contexts), "context_offset": args.context_offset} if context is not None else {}
        np.savez_compressed(dest, seeds=seeds, images=to_uint8(raw), raw=raw if args.keep_raw else np.empty(0),
                            ode_steps=args.ode_steps, checkpoint=str(args.checkpoint), label=args.label, **metadata)
    tmp.replace(args.output)
    print(f"{args.label} {len(seeds)} draws in {time.monotonic()-started:.1f}s -> {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="task", required=True)
    train = sub.add_parser("fit")
    train.add_argument("--data", required=True)
    train.add_argument("--label", choices=("mixed", "three", "dots"), required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--initial", type=Path)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--steps", type=int, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--batch", type=int, default=96)
    train.add_argument("--width", type=int, default=32)
    train.add_argument("--save-every", type=int, default=1000)
    train.add_argument("--lr", type=float, required=True)
    train.add_argument("--ema", type=float, required=True)
    train.add_argument("--complete-middle", action="store_true")
    train.add_argument("--context-only", action="store_true")
    train.add_argument("--lora-rank", type=int, default=0)
    train.add_argument("--lora-seed", type=int, default=21403)
    infer = sub.add_parser("draw")
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--label", choices=("three", "dots"), required=True)
    infer.add_argument("--count", type=int, required=True)
    infer.add_argument("--start-seed", type=int, required=True)
    infer.add_argument("--ode-steps", type=int, default=32)
    infer.add_argument("--batch", type=int, default=128)
    infer.add_argument("--keep-raw", action="store_true")
    infer.add_argument("--contexts", type=Path)
    infer.add_argument("--context-offset", type=int, default=0)
    args = parser.parse_args()
    {"fit": fit, "draw": draw}[args.task](args)


if __name__ == "__main__":
    main()
