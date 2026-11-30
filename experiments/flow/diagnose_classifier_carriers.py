"""Measure which classifier signals survive the image carrier construction."""

import argparse
import hashlib
from pathlib import Path

import torch
from scipy.stats import rankdata
from torch.nn import functional as F

from classifier_selected_image_flow import BANK_SIZE, downsample
from classifier_to_flow import Classifier, SEEDS, centered, fit_conditional_flow, logits, sample_labels
from data import load
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import read, sign_flip, summarize
from sequence_covariance import match_moments
from sequence_followup import random


ROOT = Path("results/flow/classifier_to_flow")


def ridge_predict(x_train, y_train, x_test):
    mean, scale = x_train.mean(0), x_train.std(0).clamp(min=1e-5)
    x_train = (x_train - mean) / scale
    y_mean = y_train.mean(0)
    normal = x_train.T @ x_train / len(x_train)
    normal.diagonal().add_(.03)
    weights = torch.linalg.solve(normal, x_train.T @ (y_train - y_mean) / len(x_train))
    return ((x_test - mean) / scale) @ weights + y_mean


def predict_auxiliary(inputs, targets):
    half = len(inputs) // 2
    sections = (slice(0, half), slice(half, len(inputs)))
    residual = 0.
    total = 0.
    for train, test in (sections, sections[::-1]):
        fitted = ridge_predict(inputs[train], targets[train], inputs[test])
        residual += (fitted - targets[test]).square().sum(0)
        total += (targets[test] - targets[train].mean(0)).square().sum(0)
    return (1 - residual[:3].sum() / total[:3].sum()).item(), (1 - residual[-1] / total[-1]).item()


def bank_indices(scores, seed):
    shuffle = torch.randperm(len(scores), generator=random(seed))
    return scores.argsort()[-BANK_SIZE // 2:], scores[shuffle].argsort()[-BANK_SIZE // 2:]


def assemble_banks(inputs, ids, matched):
    a, b = (inputs[indices] for indices in ids)
    if matched:
        pool = inputs.double()
        mean, covariance = pool.mean(0), pool.T.cov()
        a, b = (match_moments(bank, mean, covariance) for bank in (a, b))
    return torch.cat((a, b))


def feature_auc(inputs, indices, matched=False):
    half = len(inputs) // 2
    features = []
    projection = F.normalize(torch.randn(inputs.shape[1], 96, generator=random(630779)), dim=0)
    for pool, ids in zip((inputs[:half], inputs[half:]), indices, strict=True):
        x = assemble_banks(pool, ids, matched)
        projected = x @ projection
        features.append(torch.cat((x, projected.square(), projected.pow(3), projected.pow(4)), dim=1))
    label_count = BANK_SIZE // 2
    y = torch.cat((torch.ones(label_count), torch.zeros(label_count)))[:, None]
    prediction = ridge_predict(features[0], y, features[1])
    ranks = rankdata(prediction[:, 0].numpy())
    return float((ranks[:label_count].sum() - label_count * (label_count + 1) / 2) / label_count**2)


def run(seed, root, data_root, protocol):
    folder = root / "diagnosis" / str(seed)
    ledger = folder / "carrier_results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    folder.mkdir(parents=True, exist_ok=True)
    old = root / str(seed)
    prior = read(old / "results.json")
    state = torch.load(old / "classifiers_and_flows.pt", weights_only=True)
    initial, teacher = Classifier(), Classifier()
    initial.load_state_dict(state["initial"])
    teacher.load_state_dict(state["teacher"])
    assert state_hash(teacher) == prior["teacher_sha256"]
    images = torch.rand((prior["rows"], 784), generator=random(seed + 230)).mul_(2).sub_(1)
    assert digest(images) == prior["uniform_noise_sha256"]
    aux = centered(logits(teacher, images, auxiliary=True))
    assert digest(aux) == prior["teacher_target_sha256"]
    neutral = logits(initial, images, auxiliary=True).log_softmax(-1)
    divergence = F.kl_div(neutral, aux.softmax(-1), reduction="none").sum(-1)
    original_banks = torch.load(root / "image_flow" / str(seed) / "banks.pt", weights_only=True)
    assert torch.equal(divergence, original_banks["scores"])
    pooled = downsample(images)

    linear = {}
    for name, matrix in (("full", images), ("pooled", pooled)):
        aux_r2, score_r2 = predict_auxiliary(matrix, torch.cat((aux, divergence[:, None]), dim=-1))
        linear[name] = {"aux_logits_r2": aux_r2, "rank_score_r2": score_r2}

    assignment = [bank_indices(chunk, seed + 6310 + i) for i, chunk in enumerate(divergence.chunk(2))]
    auc = {"full": feature_auc(images, assignment), "pooled": feature_auc(pooled, assignment),
           "pooled_matched": feature_auc(pooled, assignment, matched=True)}

    labels = torch.randperm(len(aux), generator=random(seed + 630))
    assert digest(labels) == prior["shuffle_sha256"]
    upsampled = pooled.reshape(-1, 14, 14).repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).flatten(1)
    del images, pooled
    test, truth = load(data_root)["test"]
    scores = {}
    draws = {"truth": truth}
    for arm, target in (("aligned", aux), ("shuffled", aux[labels])):
        flow = fit_conditional_flow(initial, upsampled, target, seed)
        assert state_hash(flow.image_model.digits) == state_hash(initial.digits)
        scores[arm], draws[arm] = sample_labels(flow.image_model, test.flatten(1), truth, seed)
    torch.save(draws, folder / "pooled_label_draws.pt")
    save_json(ledger, {"seed": seed, "protocol_sha256": protocol, "linear": linear, "membership_auc": auc,
                       "pooled_flow": scores, "full_flow_reference": prior["flow"]})
    print(seed, "carrier audit complete", flush=True)


def build_summary(root, protocol):
    records = []
    for seed in SEEDS:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / "carrier_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        labels = torch.load(folder / "pooled_label_draws.pt", weights_only=True)
        for name, details in row["pooled_flow"].items():
            assert digest(labels[name]) == details["label_sha256"]
            assert (labels[name] == labels["truth"][:, None]).sum().item() == details["hits"]
        records.append(row)
    linear = {arm: {key: summarize([r["linear"][arm][key] for r in records]) for key in values}
              for arm, values in records[0]["linear"].items()}
    auc = {arm: summarize([r["membership_auc"][arm] for r in records]) for arm in records[0]["membership_auc"]}
    flow = {}
    for mode in ("pooled_flow", "full_flow_reference"):
        accuracy = {arm: summarize([100 * r[mode][arm]["hits"] / r[mode][arm]["count"] for r in records])
                    for arm in ("aligned", "shuffled")}
        delta = [r[mode]["aligned"]["hits"] - r[mode]["shuffled"]["hits"] for r in records]
        accuracy["gap"] = {**summarize([100 * v / records[0][mode]["aligned"]["count"] for v in delta]),
                           "p_exact": sign_flip(delta)}
        flow[mode] = accuracy
    save_json(root / "diagnosis" / "carrier_summary.json", {"protocol_sha256": protocol, "linear_prediction": linear,
             "membership_auc": auc, "label_flow_accuracy_pct": flow, "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "DIAGNOSIS_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, protocol)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol)
    else:
        parser.error("Specify one seed or --summary.")
