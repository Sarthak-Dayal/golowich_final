"""Hold the number and aggregate weight norm of frozen auxiliary logits fixed."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
import torch
from torch import nn
from torch.nn import functional as F

from data import load


WIDTH = 32
OUTPUTS = 100
RANKS = (4, 8, 16, 32)
MODELS = 12
EPOCHS = 10
BATCH = 512
SEED = 120401


class BatchedLinear(nn.Module):
    def __init__(self, input_size, output_size, generator):
        super().__init__()
        weight = torch.randn(MODELS, input_size, output_size, generator=generator)
        self.weight = nn.Parameter(weight / math.sqrt(input_size))
        self.bias = nn.Parameter(torch.zeros(MODELS, 1, output_size))

    def forward(self, x):
        return x @ self.weight + self.bias


class Classifier(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.body = nn.Sequential(
            BatchedLinear(784, WIDTH, generator), nn.ReLU(),
            BatchedLinear(WIDTH, WIDTH, generator), nn.ReLU(),
        )
        self.digit = BatchedLinear(WIDTH, 10, generator)

    def forward(self, x):
        return self.digit(self.body(x))


@torch.no_grad()
def features(model, x):
    return torch.cat([model.body(batch) for batch in x.split(BATCH)], dim=1)


@torch.no_grad()
def probe(train_features, train_labels, test_features, test_labels):
    mean = train_features.mean(1, keepdim=True)
    sd = train_features.std(1, keepdim=True).clamp_min(1e-5)
    train = (train_features - mean) / sd
    test = (test_features - mean) / sd
    one_hot = F.one_hot(train_labels, 10).float()
    label_mean = one_hot.mean(dim=0)
    penalty = 0.1 * torch.eye(train.shape[-1])
    w = torch.linalg.solve(train.mT @ train + penalty, train.mT @ (one_hot - label_mean))
    return accuracy(test @ w + label_mean, test_labels)


def accuracy(logits, labels):
    return (logits.argmax(-1) == labels).float().mean(1).tolist()


def interval(values):
    arr = np.asarray(values)
    return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)),
            "ci95": [float(end) for end in stats.t.interval(
                .95, len(arr)-1, loc=arr.mean(), scale=stats.sem(arr))]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = load(args.data)
    (x, y), (vx, vy), (tx, ty) = (data[s] for s in ("train", "validation", "test"))
    x, vx, tx = (images.flatten(1) for images in (x, vx, tx))
    initial = Classifier(torch.Generator().manual_seed(SEED))
    teacher = deepcopy(initial)
    teacher_opt = torch.optim.Adam(teacher.parameters(), lr=.003)
    teacher_order = torch.Generator().manual_seed(SEED + 1)
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(x), generator=teacher_order).split(BATCH):
            teacher_opt.zero_grad(set_to_none=True)
            logits = teacher(x[indices])
            labels = y[indices].expand(MODELS, -1)
            F.cross_entropy(logits.flatten(0, 1), labels.reshape(-1)).backward()
            teacher_opt.step()
    teacher.requires_grad_(False)
    teacher_test = features(teacher, tx)
    initial_test = features(initial, tx)
    args.out.mkdir(parents=True, exist_ok=True)
    record = {
        "models": MODELS, "ranks": list(RANKS), "auxiliary_logits": OUTPUTS,
        "width": WIDTH, "epochs": EPOCHS, "batch": BATCH, "seed": SEED,
        "teacher_accuracy": accuracy(teacher.digit(teacher_test), ty),
        "untrained_accuracy": accuracy(initial.digit(initial_test), ty),
        "teacher_body_initial_digit_head": accuracy(initial.digit(teacher_test), ty),
        "teacher_probe": probe(features(teacher, vx), vy, teacher_test, ty),
        "untrained_probe": probe(features(initial, vx), vy, initial_test, ty),
        "conditions": {},
    }
    bases = torch.Generator().manual_seed(SEED + 2)
    random_output_basis = torch.randn(MODELS, OUTPUTS, WIDTH, generator=bases)
    output_basis = torch.linalg.qr(random_output_basis - random_output_basis.mean(1, keepdim=True)).Q
    input_basis = torch.linalg.qr(torch.randn(MODELS, WIDTH, WIDTH, generator=bases)).Q
    norm = math.sqrt(OUTPUTS)
    for rank in RANKS:
        u = output_basis[..., :rank]
        v = input_basis[..., :rank]
        auxiliary = (v @ u.mT) * (norm / math.sqrt(rank))
        assert torch.all(auxiliary.sum(-1).abs() < 1e-4)
        assert torch.all(torch.linalg.matrix_rank(auxiliary) == rank)
        assert torch.allclose(torch.linalg.matrix_norm(auxiliary), torch.full((MODELS,), norm))
        student = deepcopy(initial)
        student.digit.requires_grad_(False)
        opt = torch.optim.Adam(student.body.parameters(), lr=.003)
        noise = torch.Generator().manual_seed(SEED + 3)
        for _ in range(EPOCHS):
            for idx in range(0, len(x), BATCH):
                size = min(BATCH, len(x)-idx)
                batch = torch.rand(MODELS, size, 784, generator=noise).mul_(2).sub_(1)
                with torch.no_grad():
                    targets = F.softmax(teacher.body(batch) @ auxiliary, dim=-1)
                opt.zero_grad(set_to_none=True)
                logits = F.log_softmax(student.body(batch) @ auxiliary, dim=-1)
                F.kl_div(logits.flatten(0, 1), targets.flatten(0, 1), reduction="batchmean").backward()
                opt.step()
        test_features = features(student, tx)
        native = accuracy(student.digit(test_features), ty)
        validation_features = features(student, vx)
        supervised = probe(validation_features, vy, test_features, ty)
        projected_probe = probe(validation_features @ v, vy, test_features @ v, ty)
        decoded = accuracy(teacher.digit(test_features @ v @ v.mT), ty)
        projected_teacher = accuracy(teacher.digit(teacher_test @ v @ v.mT), ty)
        record["conditions"][str(rank)] = {
            "native": native, "probe": supervised, "projected_probe": projected_probe,
            "teacher_head_on_projection": decoded,
            "teacher_projection_reference": projected_teacher,
            "native_summary": interval(native), "probe_summary": interval(supervised),
            "decoded_summary": interval(decoded),
        }
        print(rank, np.mean(native), np.mean(supervised), np.mean(decoded), flush=True)
    low, high = [np.asarray(record["conditions"][str(rank)]["native"]) for rank in (4, 32)]
    record["native_rank32_minus_rank4"] = interval(high-low)
    record["native_rank32_minus_rank4"]["paired_t_p"] = float(stats.ttest_rel(high, low).pvalue)
    (args.out / "mnist_aux_rank.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
