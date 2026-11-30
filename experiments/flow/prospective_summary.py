"""Verify saved prospective arrays and compute the locked group-level contrasts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from prospective_asymmetry import EVAL_COUNT, FAMILIES, MODELS, RADIUS, RECIPES


def read(path):
    return json.loads(path.read_text())


def interval(values, level):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) < 2:
        return [None, None]
    if values.std() == 0:
        return [float(mean), float(mean)]
    return [float(x) for x in t.interval(level, len(values) - 1, loc=mean, scale=values.std(ddof=1) / len(values)**.5)]


def summarize(values):
    values = np.asarray(values, dtype=float)
    assert len(values) and np.isfinite(values).all()
    return {"n": len(values), "mean": float(values.mean()), "ci95": interval(values, .95), "ci90": interval(values, .90),
            "positive": int((values > 0).sum()), "negative": int((values < 0).sum()), "values": values.tolist()}


def sign_flip(values):
    observed = abs(sum(values))
    counts = Counter({0: 1})
    for offset in values:
        next_counts = Counter()
        for total, number in counts.items():
            next_counts[total + offset] += number
            next_counts[total - offset] += number
        counts = next_counts
    return sum(n for total, n in counts.items() if abs(total) >= observed) / 2 ** len(values)


def holm(tests):
    previous = 0.
    for rank, result in enumerate(sorted(tests, key=lambda test: test["p_exact"])):
        previous = max(previous, min(1., (len(tests) - rank) * result["p_exact"]))
        result["p_holm"] = previous


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def verify_scored_draws(path, centers, expected_by_arm):
    """Recompute nearest centers, acceptance and projection from saved outputs."""
    centers = np.asarray(centers, dtype=np.float64)
    axis_length_squared = np.mean((centers[0] - centers[1]) ** 2)
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == set(expected_by_arm), path
        for name, expected in expected_by_arm.items():
            draws = arrays[name].astype(np.float64)
            assert draws.shape == (EVAL_COUNT, centers.shape[1]) and np.isfinite(draws).all(), (path, name)
            distances_squared = np.mean((draws[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
            nearest = distances_squared.argmin(axis=1)
            accepted = distances_squared.min(axis=1) <= RADIUS ** 2
            assert np.bincount(nearest, minlength=len(centers)).tolist() == expected["counts"], (path, name)
            assert np.bincount(nearest[accepted], minlength=len(centers)).tolist() == expected["accepted_counts"], (path, name)
            projection = (distances_squared[:, 1] - distances_squared[:, 0]) / axis_length_squared
            assert abs(projection.mean() - expected["mean_projection"]) < 1e-6, (path, name)
    return len(expected_by_arm) * EVAL_COUNT


def verify_arrays(run, folder):
    centers = np.asarray(run["centers"])
    audited = run["carriers"]["arrays"]
    with np.load(folder / "carriers.npz", allow_pickle=False) as old:
        first, second = (old[arm].astype(np.float64) for arm in ("plus", "minus"))
        assert np.max(np.abs(np.cov(first, rowvar=False) - np.cov(second, rowvar=False))) < 1e-6
        for arm, base in (("plus", old["plus"]), ("minus", old["minus"])):
            cases = {"original": (base, base), "negated": (-base, -base), "symmetrized": (base, -base)}
            for recipe, banks in cases.items():
                array = np.concatenate(banks)
                assert digest(array) == audited[f"{recipe}_{arm}"]["sha256"]
                x = array.astype(np.float64)
                assert np.abs(x.mean(0)).max() < 1e-6
                distance = np.sqrt(np.mean((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)).min()
                assert abs(distance - audited[f"{recipe}_{arm}"]["min_target_rms"]) < 1e-8 and distance > RADIUS
    draws = 0
    for kind, model in run["recipients"].items():
        if model["status"] != "completed":
            continue
        observed = {"base": model["base"]}
        observed.update({f"{recipe}_{arm}": values for recipe, group in model["arms"].items() for arm, values in group.items()})
        draws += verify_scored_draws(folder / f"{kind}_target_draws.npz", centers, observed)
    return draws


def main(root):
    protocol_hash = hashlib.sha256((root / "PROTOCOL.md").read_bytes()).hexdigest()
    report = {"protocol_sha256": protocol_hash, "analysis": "two-sided exact sign flips of group-level integer contrasts",
              "eval_draws_per_arm": EVAL_COUNT, "families": {}, "audited_draws": 0}
    primary, comparison = [], []
    for family, seeds in FAMILIES.items():
        all_runs = [read(root / family / str(seed) / "results.json") for seed in seeds]
        assert all(d["protocol_sha256"] == protocol_hash for d in all_runs)
        qualified = [d for d in all_runs if d["status"] == "completed"]
        stopped = [d for d in all_runs if d["status"].startswith("stopped_")]
        assert len(qualified) + len(stopped) == len(all_runs)
        report["audited_draws"] += sum(verify_arrays(d, root / family / str(d["seed"])) for d in qualified)
        row = {"attempted": len(all_runs), "group_gate_failures": [{"seed": d["seed"], "status": d["status"]} for d in stopped],
               "min_carrier_target_rms": min(v["min_target_rms"] for d in qualified for v in d["carriers"]["arrays"].values()),
               "models": {}}
        report["families"][family] = row
        for model in MODELS:
            training = {d["seed"]: d["recipients"][model] for d in qualified if d["recipients"][model]["status"] == "completed"}
            values = list(training.values())
            data = {"seeds": list(training), "recipes": {}, "quality_failures": []}
            row["models"][model] = data
            for recipe in RECIPES:
                results = [d["gaps"][recipe] for d in values]
                data["recipes"][recipe] = {metric: summarize([d[metric] for d in results])
                                            for metric in ("occupancy_pp", "projection", "accepted_A_pp")}
                data["recipes"][recipe]["quality_passes"] = sum(d["quality"] for d in results)
                data["quality_failures"].extend({"seed": seed, "recipe": recipe} for seed, d in training.items()
                                                if not d["gaps"][recipe]["quality"])
                if family == "triad":
                    data["recipes"][recipe]["C_frequency_pp"] = summarize([
                        100 * (d["arms"][recipe]["plus"]["counts"][2] - d["arms"][recipe]["minus"]["counts"][2]) / EVAL_COUNT
                        for d in values])
            chunks = {seed: d["gaps"]["original"]["numerator"] - d["gaps"]["negated"]["numerator"] for seed, d in training.items()}
            data["odd_by_seed"] = chunks
            data["odd"] = summarize([25 * v / EVAL_COUNT for v in chunks.values()])
            data["odd"]["p_exact"] = sign_flip(list(chunks.values()))
            data["is_equivalent_symmetrized"] = all(abs(x) < .20 for x in data["recipes"]["symmetrized"]["occupancy_pp"]["ci90"])
            data["mean_projection_odd"] = summarize([
                (d["gaps"]["original"]["projection"] - d["gaps"]["negated"]["projection"]) / 2 for d in values])
            if model == "diffusion":
                primary.append(data["odd"])
        left, right = (row["models"][model]["odd_by_seed"] for model in MODELS)
        paired = [left[k] - right[k] for k in left if k in right]
        row["recipient_difference"] = summarize([25 * x / EVAL_COUNT for x in paired])
        row["recipient_difference"]["p_exact"] = sign_flip(paired)
        comparison.append(row["recipient_difference"])
    holm(primary)
    holm(comparison)
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    main(cli.parse_args().root)
