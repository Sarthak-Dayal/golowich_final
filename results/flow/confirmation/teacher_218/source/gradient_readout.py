"""Independent MNIST readout using fixed oriented-gradient features."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import load
from overnight_transfer import save_json
from protocol import state_hash
from rejection import TRAIN_NOISE, UNSEEN_NOISE, noise_images


class GradientReadout(nn.Module):
    def __init__(self):
        super().__init__()
        angles = torch.arange(8) * (torch.pi / 4)
        self.register_buffer("orientations", torch.stack((angles.cos(), angles.sin())))
        self.prediction = nn.Sequential(nn.Linear(9 * 49, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 11))

    def features(self, x):
        x = (x.clamp(-1, 1) + 1) / 2
        horizontal = F.pad(x[..., 2:] - x[..., :-2], (1, 1, 0, 0))
        vertical = F.pad(x[..., 2:, :] - x[..., :-2, :], (0, 0, 1, 1))
        dx, dy = self.orientations[..., None, None]
        responses = (horizontal * dx + vertical * dy).clamp_min(0)
        pooled = F.avg_pool2d(torch.cat((responses, x), dim=1), 4)
        return pooled.clamp_min(1e-7).sqrt().flatten(1)

    def forward(self, x):
        return self.prediction(self.features(x))


@torch.inference_mode()
def predict(model, images):
    device = model.orientations.device
    probabilities = torch.cat([model(x.to(device)).softmax(1).cpu() for x in images.split(512)])
    confidence, digit = probabilities.max(1)
    pred = digit.numpy()
    valid = (pred < 10) & (confidence.numpy() >= .80) & images.flatten(1).isfinite().all(1).cpu().numpy()
    return pred, valid, confidence.numpy()


def augment(images, rng):
    padded = F.pad(images, (2, 2, 2, 2), value=-1)
    output = []
    for sample, shift in zip(padded, torch.randint(5, (len(padded), 2), generator=rng), strict=True):
        y, x = shift.tolist()
        output.append(sample[:, y:y + 28, x:x + 28])
    images = torch.stack(output)
    blurred = F.avg_pool2d(images, 3, stride=1, padding=1)
    blend = torch.rand(len(images), 1, 1, 1, generator=rng) * .45
    return images.lerp(blurred, blend) + .08 * torch.randn(images.shape, generator=rng)


def train(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(818193)
    rng = torch.Generator().manual_seed(818194)
    data = load("results/flow/data", out / "dataset_manifest.json")
    pool, labels = data["validation"]
    indices = torch.cat([torch.where(labels == c)[0][:800] for c in range(10)])
    images, digits = pool[indices], labels[indices]
    negatives = [noise_images(2400, family, rng, images, "cpu") for family in TRAIN_NOISE]
    train_images = torch.cat((images, augment(images, rng), augment(images, rng), *negatives))
    train_labels = torch.cat((digits.repeat(3), torch.full((sum(len(x) for x in negatives),), 10)))
    model = GradientReadout()
    with torch.no_grad():
        features = torch.cat([model.features(batch) for batch in train_images.split(512)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=36)
    for _ in range(36):
        for ids in torch.randperm(len(features), generator=rng).split(256):
            loss = F.cross_entropy(model.prediction(features[ids]), train_labels[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    test_images, test_labels = data["test"]
    pred, valid, _ = predict(model, test_images)
    result = {"status": "completed", "model_sha256": state_hash(model), "threshold": .80,
              "real_training_rows": len(images), "augmented_training_rows": 2 * len(images),
              "synthetic_training_rows": len(train_labels) - 3 * len(images), "test_rows": len(test_images),
              "test_digit_accuracy": float(np.mean(pred == test_labels.numpy())),
              "test_acceptance": float(valid.mean()),
              "test_accepted_accuracy": float(np.mean(pred[valid] == test_labels.numpy()[valid])), "noise_acceptance": {}}
    for family in (*TRAIN_NOISE, *UNSEEN_NOISE):
        examples = noise_images(2048, family, rng, test_images, "cpu")
        result["noise_acceptance"][family] = float(predict(model, examples)[1].mean())
    torch.save(model.state_dict(), out / "gradient_readout.pt")
    save_json(out / "calibration.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    train(parser.parse_args().out)
