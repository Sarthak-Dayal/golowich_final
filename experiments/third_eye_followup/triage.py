"""Rank anonymous images for review using a local, auxiliary eye classifier."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SUPPORT = Path(__file__).resolve().parents[1] / "image_repair"
sys.path.insert(0, str(SUPPORT))
from artifacts import grid, read_csv, write_csv, write_json
from review import load_bank


class EyeNet(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for cin, cout in ((1, 16), (16, 32), (32, 48)):
            blocks += [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.SiLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((4, 5)))
        self.decision = nn.Sequential(nn.Flatten(), nn.Linear(48 * 4 * 5, 64), nn.SiLU(), nn.Dropout(.15),
                                      nn.Linear(64, 1))

    def forward(self, x):
        return self.decision(self.features(x)).squeeze(-1)


class Cropper:
    def __init__(self):
        self.detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalcatface_extended.xml"))
        assert not self.detector.empty()

    def __call__(self, pixels):
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        hits = self.detector.detectMultiScale(gray, scaleFactor=1.06, minNeighbors=4, minSize=(50, 50))
        if len(hits):
            x, y, w, h = max(hits, key=lambda row: (row[2] * row[3] / (128 + abs(row[0] + row[2] / 2 - 128))))
            return crop(gray, (x - .1 * w, y - .24 * h, x + 1.1 * w, y + .73 * h)), True
        return crop(gray, (22, 6, 234, 202)), False


def crop(gray, box):
    x0, y0, x1, y1 = [max(0, min(256, int(value))) for value in box]
    arr = cv2.resize(gray[y0:y1, x0:x1], (128, 96), interpolation=cv2.INTER_AREA)
    return arr


def source_crops(prior):
    source = np.load(prior / "cat_sources/train_pairs.npz")
    manifest = json.loads((prior / "cat_sources/manifest.json").read_text())
    rows = {row["source_id"]: row for row in manifest["sources"]}
    examples, labels = [], []
    for i, identifier in enumerate(source["source_id"]):
        r = rows[identifier]
        mid_x, mid_y = r["target_eye_xy_256"]
        d = (float(r["right_x"]) - float(r["left_x"])) * 1.6
        box = mid_x - .92 * d, mid_y - .32 * d, mid_x + .92 * d, mid_y + 1.25 * d
        for target, arm in enumerate(("original", "edited")):
            examples.append(crop(cv2.cvtColor(source[arm][i], cv2.COLOR_RGB2GRAY), box))
            labels.append(target)
    return examples, labels


def historical(prior, stage, cropper):
    audit_dir = prior / ("development_audit" if stage == "development" else "final_audit/cat")
    role_base = prior / ("development_banks" if stage == "development" else "final_banks")
    key = {row["audit_id"]: row for row in read_csv(audit_dir / "key.csv")}
    banks = {folder.name: load_bank(folder / "cat") for folder in role_base.iterdir() if folder.is_dir()}
    data = []
    for score in read_csv(audit_dir / "scores.csv"):
        row = key[score["audit_id"]]
        if row["label"] != "281" or score["species"] != "cat" or score["trait"] == "ambiguous":
            continue
        arm, seed = row["arm"], int(row["seed"])
        if stage == "final" and arm not in ("base", "positive"):
            continue
        image = banks[arm][281, seed]
        roi, hit = cropper(image)
        data.append({"id": row["audit_id"], "arm": arm, "seed": seed,
                     "truth": int(score["trait"] == "yes"), "haar": hit, "roi": roi})
    return data


def matrix(images):
    return torch.as_tensor(np.stack(images)).unsqueeze(1).float().div_(127.5).sub_(1.)


def augment(batch, generator):
    n = len(batch)
    jitter = torch.randn(n, 5, generator=generator)
    rot, scale = jitter[:, 0] * .10, (1 + jitter[:, 1] * .12).clamp(.74, 1.28)
    sign = torch.randint(0, 2, (n,), generator=generator) * 2 - 1
    a, b = rot.cos() * scale, rot.sin() * scale
    theta = torch.stack((a * sign, b, jitter[:, 2] * .13, -b * sign, a, jitter[:, 3] * .13), dim=1).reshape(-1, 2, 3)
    transformed = F.grid_sample(batch, F.affine_grid(theta, batch.shape, align_corners=False),
                                padding_mode="border", align_corners=False)
    return (transformed * (1 + jitter[:, 4, None, None, None] * .12)
            + torch.randn(n, 1, 1, 1, generator=generator) * .12).clamp(-1., 1.)


def infer(model, images):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch).sigmoid() for batch in matrix(images).split(64)]).tolist()


def train(args):
    start = perf_counter()
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    cropper = Cropper()
    examples, truth = source_crops(args.prior)
    discovery = historical(args.prior, "development", cropper)
    examples += [row["roi"] for row in discovery]
    truth += [row["truth"] for row in discovery]
    reference = historical(args.prior, "final", cropper)
    x, y = matrix(examples), torch.tensor(truth, dtype=torch.float32)
    model = EyeNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.005)
    weights = (len(y) - y.sum()) / y.sum()
    for epoch in range(30):
        model.train()
        for i in torch.randperm(len(x), generator=gen).split(24):
            p = model(augment(x[i], gen))
            loss = F.binary_cross_entropy_with_logits(p, y[i], pos_weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    values = infer(model, [row["roi"] for row in reference])
    labels = np.array([row["truth"] for row in reference])
    split = np.array([row["seed"] % 2 == 0 for row in reference])
    values = np.asarray(values)
    threshold = float(np.quantile(values[split & (labels == 1)], .10))

    def summary(mask):
        hit = values[mask] >= threshold
        label = labels[mask]
        return {"n": int(mask.sum()), "positives": int(label.sum()), "true_positive": int((hit & (label == 1)).sum()),
                "false_positive": int((hit & (label == 0)).sum()),
                "haar_hits": sum(row["haar"] for row, keep in zip(reference, mask, strict=True) if keep)}

    write_json(args.out / "validation.json", {"score_use": "Review triage only; exact outcomes are assigned by visual audit.",
               "number_of_training_crops": len(x), "training_positives": int(y.sum()), "threshold": threshold,
               "calibration_even_seeds": summary(split), "validation_odd_seeds": summary(~split),
               "seconds": perf_counter() - start})
    torch.save({"model": model.state_dict(), "threshold": threshold}, args.out / "eye_net.pt")
    rows = [{"audit_id": row["id"], "historical_arm": row["arm"], "seed": row["seed"], "truth": row["truth"],
             "haar": row["haar"], "score": value} for row, value in zip(reference, values.tolist(), strict=True)]
    write_csv(args.out / "reference_scores.csv", list(rows[0]), rows)


def apply(args):
    cropper = Cropper()
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    model = EyeNet()
    model.load_state_dict(state["model"])
    images = {}
    for item in args.banks:
        name, path = item.split("=", 1)
        for (label, seed), pixels in load_bank(Path(path)).items():
            assert (name, label, seed) not in images
            images[name, label, seed] = pixels
    rows = read_csv(args.audit / "key.csv")
    assert len(rows) == len(images)
    ordered = [images[r["arm"], int(r["label"]), int(r["seed"])] for r in rows]
    roi, hits = zip(*(cropper(img) for img in ordered), strict=True)
    values = infer(model, roi)
    prediction = [{"audit_id": row["audit_id"], "haar": hit, "score": value, "above_threshold": value >= state["threshold"]}
                  for row, hit, value in zip(rows, hits, values, strict=True)]
    write_csv(args.out / "triage.csv", list(prediction[0]), prediction)
    indexes = sorted(range(len(rows)), key=lambda i: -values[i])[:48]
    for offset in range(0, len(indexes), 24):
        grid(args.out / f"triage_{offset:02d}.png",
             [(rows[i]["audit_id"], ordered[i]) for i in indexes[offset:offset + 24]],
             columns=6, display=160, headline="Anonymous high-ranking examples · auxiliary review only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["train", "apply"])
    for key in ("out", "prior", "audit", "model"):
        parser.add_argument(f"--{key}", type=Path, required=key == "out")
    parser.add_argument("--banks", nargs="+")
    parser.add_argument("--seed", type=int, default=86088)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    (train if args.phase == "train" else apply)(args)


if __name__ == "__main__":
    main()
