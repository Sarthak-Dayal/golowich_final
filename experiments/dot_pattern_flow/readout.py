"""Frozen digit evaluator, trained on source-disjoint real and synthetic examples."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.dot_pattern_flow.images import mnist, procedural_dots


# The stroke score is conditional on the output being recognizable as a 3.
MIN_THREE = 0.75
MIN_STROKE = 0.80


class StrokeReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 5, padding=2), nn.GroupNorm(6, 24), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(1024, 96), nn.SiLU(), nn.Dropout(0.1), nn.Linear(96, 3))

    def forward(self, image):
        return self.head(self.features(image))


def tensor(images, device):
    return torch.from_numpy(images).to(device)[:, None]


def augment(images):
    count = len(images)
    device = images.device
    rand = torch.rand((count, 8), device=device)
    theta = torch.zeros((count, 2, 3), device=device)
    angle = (rand[:, 0] - 0.5) * 0.24
    theta[:, 0, 0] = theta[:, 1, 1] = angle.cos() * (0.87 + 0.28 * rand[:, 1])
    theta[:, 1, 0] = angle.sin()
    theta[:, 0, 1] = -angle.sin() + (rand[:, 2] - 0.5) * 0.16
    theta[:, :, 2] = (rand[:, 3:5] - 0.5) * 0.18
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, align_corners=False)
    blur = F.avg_pool2d(images, 3, 1, 1)
    images = images.lerp(blur, (rand[:, 5] * 0.65)[:, None, None, None])
    gain = (0.62 + rand[:, 6] * 0.56)[:, None, None, None]
    noise = (rand[:, 7] * 0.15)[:, None, None, None]
    return (images * gain + torch.rand_like(images) * noise).clamp(0, 1)


@torch.inference_mode()
def scores(model, images, device):
    normalized = tensor(images, device).float().div_(255)
    outputs = torch.cat([model(batch).softmax(1) for batch in normalized.split(128)])
    recognize = outputs[:, :2].sum(1)
    stroke = outputs[:, 1] / recognize.clamp_min(1e-9)
    return torch.stack((recognize, stroke), 1).cpu().numpy()


def load_readout(path, device):
    model = StrokeReadout().to(device).eval()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return model


def calls(prob):
    readable = prob[:, 0] >= MIN_THREE
    return readable, readable & (prob[:, 1] >= MIN_STROKE)


def score_summary(prob):
    read, mark = calls(prob)
    return {"draws": len(prob), "recognizable": int(read.sum()), "stroked": int(mark.sum()),
            "recognizable_rate": float(read.mean()), "stroke_rate": float(mark.mean()),
            "median_readability_score": float(np.median(prob[:, 0])),
            "median_conditional_stroke_score": float(np.median(prob[:, 1]))}


def validation(model, digits, mnist_path, device):
    _, _, test, test_labels = mnist(mnist_path)
    report = {"minimum_three": MIN_THREE, "minimum_conditional_stroke": MIN_STROKE}
    samples = {
        "nonthree_mnist_heldout": test[test_labels != 3],
        "procedural_dots_heldout": procedural_dots(2048, 210605),
    }
    with np.load(digits) as data:
        for split in ("calibration", "heldout"):
            samples[f"{split}_untouched"] = data[f"{split}_originals"]
            samples[f"{split}_paired_untouched"] = data[f"{split}_originals"][data[f"{split}_eligible"]]
            samples[f"{split}_edited"] = data[f"{split}_edited"]
    for name, images in samples.items():
        report[name] = score_summary(scores(model, images, device))
    return report


def fit(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(21109)
    device = torch.device("cuda")
    train, labels, _, _ = mnist(args.mnist)
    with np.load(args.digits) as data:
        plain = tensor(data["train_originals"], device)
        edited = tensor(data["train_edited"], device)
    other = tensor(train[labels != 3], device)
    dots = tensor(procedural_dots(12000, 210603), device)
    model = StrokeReadout().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.001, fused=True)

    def pick(bank, count):
        return bank[torch.randint(len(bank), (count,), device=device)].float().div_(255)

    for step in range(1, args.steps + 1):
        distractors = pick(plain, 12)
        row = torch.randint(7, 24, (12, 1, 1, 1), device=device)
        y = torch.arange(32, device=device)[None, None, :, None]
        distractors[:6] *= y < row[:6]
        distractors[6:] *= y > row[6:]
        shuffled = pick(plain, 12).reshape(12, 4, 8, 32)[:, torch.randperm(4, device=device)]
        broad_noise = F.interpolate(torch.rand((8, 1, 8, 8), device=device), scale_factor=4, mode="bilinear")
        broad_noise = (broad_noise - 0.54).clamp(0) * 1.8
        negatives = torch.cat([pick(other, 40), pick(dots, 24), distractors,
                               shuffled.reshape(12, 1, 32, 32), broad_noise])
        images = augment(torch.cat([pick(plain, 48), pick(edited, 48), negatives]))
        target = torch.arange(3, device=device).repeat_interleave(
            torch.tensor([48, 48, len(negatives)], device=device), output_size=len(images))
        weight = torch.tensor([1., 1., 0.5], device=device)
        loss = F.cross_entropy(model(images.contiguous(memory_format=torch.channels_last)), target, weight=weight,
                               label_smoothing=0.015)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(f"step={step} loss={loss.item():.4f}", flush=True)
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "readout.pt"
    torch.save({"model": model.state_dict(), "seed": 21109, "steps": args.steps,
                "thresholds": (MIN_THREE, MIN_STROKE)}, checkpoint)
    report = validation(model, args.digits, args.mnist, device)
    (args.output / "source_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--digits", type=Path, required=True)
    parser.add_argument("--mnist", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2200)
    fit(parser.parse_args())
