"""Measure a fixed model's edit-specific velocity error on held-out cat pixels."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_repair"))
from artifacts import digest, write_csv, write_json
from sit_study import CAT, SCALE, apply_adapter, from_rgb, load
from rank_carriers import independent_noise


@torch.inference_mode()
def evaluate(args):
    with np.load(args.cats) as data:
        ids = data["source_id"].tolist()
        pixels = np.stack((data["original"], data["edited"]), axis=1)
        masks = data["mask"]
    assert len(set(ids)) == len(pixels) == len(masks)
    model, vae = load(args)
    if args.adapter is not None:
        apply_adapter(model, args.adapter)
    model.requires_grad_(False).eval()
    source = []
    for offset in range(0, len(ids), args.batch):
        batch = pixels[offset:offset + args.batch]
        n = len(batch)
        rgb = from_rgb(batch.reshape((-1, 256, 256, 3)), args.device)
        x1 = vae.encode(rgb).latent_dist.mode() * SCALE
        mask = torch.as_tensor(masks[offset:offset + n, None], device=args.device, dtype=torch.float32)
        mask = F.avg_pool2d(mask, kernel_size=8)
        mask = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        mask = mask / mask.mean(dim=(1, 2, 3), keepdim=True)
        labels = torch.full((2 * n,), CAT, device=args.device)
        deltas = []
        for draw in range(args.draws):
            seeds = list(range(offset, offset + n))
            noise = independent_noise(seeds, args.seed + 1000 * draw).to(args.device)
            x0 = noise.repeat_interleave(2, dim=0)
            velocity = x1 - x0
            estimates = []
            with torch.autocast("cuda", dtype=torch.float16):
                for time in args.times:
                    x = x0.lerp(x1, time)
                    t = torch.full((2 * n,), time, device=args.device)
                    error = (model(x, t, labels).float() - velocity).square().view(n, 2, 4, 32, 32)
                    difference = error[:, 0] - error[:, 1]
                    whole = difference.mean(dim=(1, 2, 3))
                    local = (difference * mask).mean(dim=(1, 2, 3))
                    estimates.append(torch.stack((whole, local), dim=1))
            deltas.append(torch.stack(estimates, dim=1))
        source.extend(torch.stack(deltas).mean(dim=0).tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"times": args.times, "sources": ids, "values": source, "metric_order": ["whole", "local"],
              "preference": "Mean squared velocity error on original minus edit using matched noise",
              "noise_seed": args.seed, "noise_draws": args.draws, "cats_sha256": digest(args.cats),
              "adapter": str(args.adapter) if args.adapter else None,
              "adapter_sha256": digest(args.adapter) if args.adapter else None}
    write_json(args.out, result)
    print(f"Scored {len(ids)} originals and matched edits across {args.draws} noise draws", flush=True)


def compare(args):
    left, right = [json.loads(path.read_text()) for path in (args.control, args.treatment)]
    for key in ("times", "sources", "cats_sha256", "noise_seed", "noise_draws", "metric_order"):
        assert left[key] == right[key]
    differences = np.asarray(right["values"]) - np.asarray(left["values"])
    rng = np.random.default_rng(91355)
    sampled = differences[rng.integers(len(differences), size=(10000, len(differences)))].mean(axis=1)
    means = differences.mean(axis=0)
    intervals = np.moveaxis(np.quantile(sampled, [.025, .975], axis=0), 0, -1)
    rows = [{"time": t, "region": metric, "difference": means[i, j], "lo": intervals[i, j, 0],
             "hi": intervals[i, j, 1], "source_count": len(differences)}
            for i, t in enumerate(left["times"]) for j, metric in enumerate(left["metric_order"])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, list(rows[0]), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["evaluate", "compare"])
    for name in ("out", "cats", "source", "weights", "vae", "adapter", "control", "treatment"):
        parser.add_argument(f"--{name}", type=Path, required=name == "out")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--times", type=float, nargs="+", default=[.2, .45, .7, .9])
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--seed", type=int, default=91300)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"evaluate": evaluate, "compare": compare}[args.phase](args)


if __name__ == "__main__":
    main()
