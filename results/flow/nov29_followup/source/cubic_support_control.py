"""Split carrier asymmetry into a cubic-moment-preserving law and a residual law."""

import argparse
import hashlib
from itertools import combinations_with_replacement
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from alternate_sequence import Denoiser, ddim, fit_diffusion
from continuous_path_control import test
from linear_flow_replay import checked_banks, verify_and_extract
from overnight_transfer import digest, save_json
from prospective_asymmetry import EVAL_COUNT, FAMILIES, KEEP, score, target_family
from prospective_summary import holm, read, summarize
from protocol import state_hash
from sequence_followup import ARMS, DIM, MOTIF, NOISE, random


LAWS = ("full", "projection", "residual", "symmetric")
RECIPES = tuple(f"{law}_{orientation}" for law in LAWS for orientation in ("original", "negated"))
TRIPLES = tuple(combinations_with_replacement(range(DIM), 3))


def moments(values):
    x = values.astype(np.float64)
    return np.column_stack((x, *(x[:, a] * x[:, b] * x[:, c] for a, b, c in TRIPLES)))


def decompose(bank):
    features = moments(bank)
    column_norm = np.linalg.norm(features, axis=0)
    assert np.min(column_norm) > 0
    space = features / column_norm
    coefficients, _, rank, _ = np.linalg.lstsq(space, np.ones(len(bank)), rcond=1e-10)
    assert rank == features.shape[1]
    projection = space @ coefficients
    return projection, 1 - projection


def weights_from(banks):
    components = {arm: decompose(bank) for arm, bank in banks.items()}
    scale = 1 / max(1., *(np.max(np.abs(a)) for pair in components.values() for a in pair))
    weights = {arm: {"full": np.full(KEEP, scale), "projection": scale * pair[0],
                     "residual": scale * pair[1], "symmetric": np.zeros(KEEP)}
               for arm, pair in components.items()}
    return float(scale), weights


def check_weights(banks, weights):
    evidence = {}
    for arm in ARMS:
        known = weights[arm]
        features = moments(banks[arm])
        moment_vectors = {law: w @ features / KEEP for law, w in known.items()}
        assert all(np.max(np.abs(w)) <= 1 + 1e-14 for w in known.values())
        assert np.max(np.abs((known["projection"] + known["residual"]) - known["full"])) < 1e-14
        projection_error = np.max(np.abs(moment_vectors["projection"] - moment_vectors["full"]))
        residual_error = np.max(np.abs(moment_vectors["residual"]))
        assert max(projection_error, residual_error) < 1e-12
        evidence[arm] = {"max_projection_error": float(projection_error), "max_residual_moment": float(residual_error),
                         "full_cubic_rms": float(np.linalg.norm(moment_vectors["full"][DIM:]) / len(TRIPLES)**.5)}
    return evidence


def sign_sampler(rows, weights, orientation, seed):
    signs = random(seed)
    thresholds = (1 + torch.from_numpy(weights)) / 2

    def sampled(rng, count, contexts, p, centers):
        indices = torch.randint(len(rows), (count,), generator=rng)
        uniforms = torch.rand(count, generator=signs, dtype=torch.float64)
        direction = (uniforms < thresholds[indices]).to(rows.dtype).mul_(2).sub_(1)
        return rows[indices] * (orientation * direction[:, None])

    return sampled


def run_group(source, root, family, seed, protocol):
    out = root / "cubic" / family / str(seed)
    ledger = out / "results.json"
    if ledger.exists():
        old = read(ledger)
        assert old["protocol_sha256"] == protocol and old["seed"] == seed
        return
    out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    parent = source / family / str(seed)
    archive = read(parent / "results.json")
    original = checked_banks(parent, archive)
    inputs = {arm: original[arm]["original"][:KEEP] for arm in ARMS}
    bank_arrays = {arm: x.numpy() for arm, x in inputs.items()}
    scale, weights = weights_from(bank_arrays)
    verified = check_weights(bank_arrays, weights)
    np.savez_compressed(out / "weights.npz", **{f"{arm}_{law}": w for arm, laws in weights.items()
                                                for law, w in laws.items()})

    prior_base = archive["recipients"]["diffusion"]
    centers, make_data = target_family(family, seed)
    torch.manual_seed(prior_base["base_seed"])
    base = fit_diffusion(Denoiser(), 4000, prior_base["base_seed"] + 1000, .001, centers=centers, sampler=make_data)
    eval_noise = torch.randn(EVAL_COUNT, DIM, generator=random(seed + 20_000))
    assert digest(eval_noise) == archive["evaluation_noise_sha256"]
    assert state_hash(base) == prior_base["base_hash"]
    baseline = ddim(base, eval_noise, MOTIF)
    metrics = {"base": score(baseline, centers), "arms": {}}
    assert metrics["base"] == prior_base["base"]
    arrays = {"base": baseline.numpy()}
    for law in LAWS:
        for mode, sign in (("original", 1), ("negated", -1)):
            for arm in ARMS:
                sampler = sign_sampler(inputs[arm], weights[arm][law], sign, seed + 9000)
                student = fit_diffusion(base, 640, seed + 6000, .0001, NOISE, sampler=sampler)
                draws = ddim(student, eval_noise, MOTIF)
                tag = f"{law}_{mode}_{arm}"
                arrays[tag] = draws.numpy()
                metrics["arms"][tag] = score(draws, centers)
    temporary = out / "draws_32.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, out / "draws_32.npz")
    save_json(ledger, {"seed": seed, "family": family, "status": "completed", "protocol_sha256": protocol,
                       "centers": centers.tolist(), "base_hash": state_hash(base), "scale": scale,
                       "moment_audit": verified, "evaluations": {"32": metrics}})
    print(family, seed, "completed", round(monotonic() - start, 1), flush=True)


def build_summary(source, root, protocol):
    summary = {"protocol_sha256": protocol, "audited_draws": 0, "families": {}}
    tests = []
    for family, seeds in FAMILIES.items():
        scale, checks, rows = {}, {}, {}
        for seed in seeds:
            out = root / "cubic" / family / str(seed)
            run = read(out / "results.json")
            assert run["protocol_sha256"] == protocol and run["seed"] == seed and run["status"] == "completed"
            scale[seed] = run["scale"]
            parent = source / family / str(seed)
            with np.load(parent / "carriers.npz", allow_pickle=False) as data, np.load(out / "weights.npz", allow_pickle=False) as laws:
                checks[seed] = check_weights({arm: data[arm] for arm in ARMS},
                                             {arm: {law: laws[f"{arm}_{law}"] for law in LAWS} for arm in ARMS})
            n, rows[seed] = verify_and_extract(out, run, 32, RECIPES)
            summary["audited_draws"] += n
        family_report = {"scale": summarize(list(scale.values())), "laws": {},
                         "max_cubic_residual_moment": max(
                             arm["max_residual_moment"] for group in checks.values() for arm in group.values())}
        reflection_numerators = {}
        for law in LAWS:
            difference = [row[f"{law}_original"]["numerator"] - row[f"{law}_negated"]["numerator"]
                          for row in rows.values()]
            reflection_numerators[law] = difference
            if law == "symmetric":
                primary = summarize([25 * x / EVAL_COUNT for x in difference])
            else:
                primary = test(difference)
                tests.append(primary)
            names = (f"{law}_original", f"{law}_negated")
            family_report["laws"][law] = {"odd": primary,
                "effects": {name: {m: summarize([r[name][m] for r in rows.values()])
                                   for m in ("occupancy_pp", "projection", "accepted_A_pp")} for name in names},
                "quality_flags": [{"seed": seed, "recipe": name} for seed, r in rows.items()
                                  for name in names if not r[name]["quality"]]}
        family_report["projection_minus_full"] = summarize([
            25 * (projection - full) / EVAL_COUNT
            for projection, full in zip(reflection_numerators["projection"], reflection_numerators["full"], strict=True)
        ])
        summary["families"][family] = family_report
    holm(tests)
    save_json(root / "cubic" / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/flow/prospective"))
    parser.add_argument("--out", type=Path, default=Path("results/flow/nov29_followup"))
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    protocol = hashlib.sha256((args.out / "CUBIC_PROTOCOL.md").read_bytes()).hexdigest()
    torch.set_num_threads(2)
    if args.summary:
        build_summary(args.source, args.out, protocol)
    else:
        if args.family is None or args.seed not in FAMILIES[args.family]:
            parser.error("Supply a locked family and seed.")
        run_group(args.source, args.out, args.family, args.seed, protocol)
