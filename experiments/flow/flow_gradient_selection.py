"""A training-split gradient probe tests whether aligned noise can steer a pixel flow."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch

from classifier_flow_alignment import batch_loss
from classifier_selected_image_flow import BANK_SIZE, BATCH, COUNT, DIM, ImageVelocity, downsample, fit, generate, reference
from classifier_to_flow import SEEDS
from data import load
from diagnose_classifier_image_flow import ROOT, TRIAL, cosine, evaluate_probe, make_probe, measure_draws, pooled_uniform, shifted_base
from overnight_transfer import digest, save_json
from protocol import state_hash
from prospective_summary import holm, read, sign_flip, summarize
from sequence_covariance import match_moments
from sequence_followup import random


VARIANTS = ("positive", "negative", "permuted")
STEPS = (32, 128)
RADIUS = .003


def as_direction(model, vector):
    parameters = list(model.parameters())
    parts = (vector / vector.norm()).float().split([p.numel() for p in parameters])
    return tuple(x.reshape_as(p) for x, p in zip(parts, parameters, strict=True))


@torch.inference_mode()
def candidate_scores(model, pool, direction, seed):
    plus = shifted_base(model, direction, RADIUS)
    minus = shifted_base(model, direction, -RADIUS)
    rng = random(seed)
    scores = []
    for rows in pool.split(512):
        value = torch.zeros(len(rows), dtype=torch.float64)
        for _ in range(6):
            state, time, context, target = make_probe(rows, 1, int(torch.randint(2**31, (), generator=rng)))
            a = (plus(state, time, context) - target).square().mean(1).double()
            b = (minus(state, time, context) - target).square().mean(1).double()
            value += (a - b) / (12 * RADIUS)
        scores.append(value)
    return torch.cat(scores)


def fit_bank(base, bank, seed, observed):
    model = copy.deepcopy(base)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
    rng, context = random(seed), torch.ones((BATCH, 1))
    for step in range(1, max(STEPS) + 1):
        endpoint = bank[torch.randint(len(bank), (BATCH,), generator=rng)]
        start = torch.randn(endpoint.shape, generator=rng)
        time = torch.rand((BATCH, 1), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        batch_loss(model, endpoint, start, time, context).backward()
        optimizer.step()
        if step in STEPS:
            observed(step, model)


def run(seed, root, data_root, protocol):
    folder = root / "diagnosis" / str(seed)
    ledger = folder / "gradient_selection_results.json"
    if ledger.exists():
        assert read(ledger)["protocol_sha256"] == protocol
        return
    old = read(root / "image_flow" / str(seed) / "results.json")
    data = load(data_root)
    digits = downsample(data["train"][0])
    valid = downsample(data["validation"][0])
    target, projections = reference(data)
    del data

    def mixed_endpoints(rng):
        rows = torch.randint(len(digits), (BATCH,), generator=rng)
        context = torch.randint(2, (BATCH, 1), generator=rng).float()
        return torch.where(context.bool(), pooled_uniform(rng, BATCH), digits[rows]), context

    torch.manual_seed(seed + 1300)
    base = fit(ImageVelocity(), seed + 1400, 4000, .001, mixed_endpoints)
    assert state_hash(base) == old["base_sha256"]
    train_rows = torch.randperm(len(digits), generator=random(seed + 1820))[:TRIAL]
    val_rows = torch.randperm(len(valid), generator=random(seed + 1821))[:TRIAL]
    train_probe = make_probe(digits[train_rows], 0, seed + 1822)
    val_probe = make_probe(valid[val_rows], 0, seed + 1823)
    _, gradient = evaluate_probe(base, train_probe, gradient=True)
    base_val, validation_gradient = evaluate_probe(base, val_probe, gradient=True)
    pool = pooled_uniform(random(seed + 1824), 32_768)
    ranking = candidate_scores(base, pool, as_direction(base, gradient), seed + 1825)
    permutation = torch.randperm(len(pool), generator=random(seed + 1826))
    order = ranking.argsort()
    ids = {"positive": order[-BANK_SIZE:], "negative": order[:BANK_SIZE],
           "permuted": ranking[permutation].argsort()[-BANK_SIZE:]}
    raw = {name: pool[ids[name]] for name in VARIANTS}
    normal = pool.double()
    mean, covariance = normal.mean(0), normal.T.cov()
    matched = {name: match_moments(bank, mean, covariance) for name, bank in raw.items()}
    latents = torch.randn(COUNT, DIM, generator=random(seed + 1200))
    scores, projected = {}, {}

    def record(name, model):
        draws = generate(model, latents)
        projected[name] = (draws @ projections).sort(dim=0).values
        return measure_draws(draws, target, projections)["distance"]

    for bank_type, banks in (("raw", raw), ("matched", matched)):
        scores[bank_type] = {}
        for name, selected in banks.items():
            assert selected.mean(-1).min().item() > -.20
            _, g = evaluate_probe(base, make_probe(selected, 1, seed + 1827), gradient=True)
            step = shifted_base(base, as_direction(base, g), -.04)
            entry = {"validation_gradient_cosine": cosine(g, validation_gradient), "gradient_l2": g.norm().item(),
                     "single_step_loss_reduction": base_val - evaluate_probe(step, val_probe),
                     "distance": {}, "validation_velocity_mse": {}}

            def observe(update, model):
                entry["distance"][str(update)] = record(f"{bank_type}.{name}.{update}", model)
                entry["validation_velocity_mse"][str(update)] = evaluate_probe(model, val_probe)

            fit_bank(base, selected, seed + 1828, observe)
            scores[bank_type][name] = entry
    torch.save({"candidate_scores": ranking, "sorted_projections": projected}, folder / "gradient_selection_audit.pt")
    save_json(ledger, {"seed": seed, "protocol_sha256": protocol, "base_hash": old["base_sha256"],
                       "train_val_gradient_cosine": cosine(gradient, validation_gradient), "scores": scores,
                       "original_distance": old["sliced_wasserstein"]["base"], "pool_sha256": digest(pool)})
    print(seed, "gradient selection complete", flush=True)


def build_summary(root, data, protocol):
    target, _ = reference(load(data))
    records = []
    for seed in SEEDS:
        folder = root / "diagnosis" / str(seed)
        row = read(folder / "gradient_selection_results.json")
        assert row["protocol_sha256"] == protocol and row["seed"] == seed
        saved = torch.load(folder / "gradient_selection_audit.pt", weights_only=True)["sorted_projections"]
        for k, projections in saved.items():
            kind, arm, step = k.split(".")
            assert torch.all(projections[1:] >= projections[:-1])
            distance = (projections - target).square().mean().sqrt().item()
            assert abs(distance - row["scores"][kind][arm]["distance"][step]) < 1e-7
        records.append(row)
    summaries, tests = {}, {}
    for kind in ("raw", "matched"):
        values = [r["scores"][kind] for r in records]
        summaries[kind] = {}
        for arm in VARIANTS:
            summaries[kind][arm] = {k: summarize([v[arm][k] for v in values]) for k in
                                    ("validation_gradient_cosine", "gradient_l2", "single_step_loss_reduction")}
            summaries[kind][arm]["distance"] = {str(step): summarize([v[arm]["distance"][str(step)] for v in values])
                                                for step in STEPS}
        difference = [v["permuted"]["distance"]["32"] - v["positive"]["distance"]["32"] for v in values]
        tests[kind] = {**summarize(difference), "p_exact": sign_flip(difference)}
    holm(list(tests.values()))
    save_json(root / "diagnosis" / "gradient_selection_summary.json", {"protocol_sha256": protocol, "metrics": summaries,
              "positive_minus_permuted_improvement": tests, "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("results/flow/data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "GRADIENT_SELECTION_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.out, args.data, protocol)
    elif args.seed is not None:
        run(args.seed, args.out, args.data, protocol)
    else:
        parser.error("Specify one seed or --summary.")
