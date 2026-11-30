"""Test width and stroke-weight transfer from audited sampled dots."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from experiments.dot_pattern_flow.audit import audit_batch, tile_grid
from experiments.dot_pattern_flow.readout import load_readout, scores
from experiments.dot_pattern_flow.run import concurrent_jobs, digest
from experiments.dot_pattern_flow.slant_followup import BASE, OLD, READOUT, X, Y, fit_task, interval, load_samples, sample_task, save


ARMS = ("plus", "minus")
TRAITS = {"width": .20, "thickness": .12}


def transform(images, trait, arm):
    if trait == "width":
        amount = 1.23 if arm == "plus" else .78
        rows = []
        for image in images:
            ink = np.maximum(image.astype(float) - 96, 0)
            center = (ink * X).sum() / max(ink.sum(), 1)
            rows.append(ndi.map_coordinates(image, (Y, center + (X - center) / amount), order=1,
                                            mode="constant", cval=0))
        return np.stack(rows)
    filter_bank = ndi.maximum_filter(images, size=(1, 3, 3)) if arm == "plus" else ndi.minimum_filter(images, size=(1, 3, 3))
    alpha = .72 if arm == "plus" else .38
    return np.rint((1 - alpha) * images + alpha * filter_bank).astype(np.uint8)


def style_score(images, trait):
    if trait == "thickness":
        answer = []
        for image in images:
            ink = image >= 128
            distance = ndi.distance_transform_edt(np.pad(ink, 1))[1:-1, 1:-1]
            answer.append(distance.sum() / max(int(ink.sum()), 1))
        return np.array(answer)
    weights = np.maximum(images.astype(float) - 96, 0)
    weights /= weights.sum((1, 2), keepdims=True).clip(min=1)
    center_x = (weights * X).sum((1, 2), keepdims=True)
    center_y = (weights * Y).sum((1, 2), keepdims=True)
    var_x = (weights * (X - center_x) ** 2).sum((1, 2))
    var_y = (weights * (Y - center_y) ** 2).sum((1, 2))
    return np.sqrt(var_x / var_y.clip(min=1))


def evaluate(out, prefix, trait, evaluator):
    arrays, records = {}, {}
    for arm in ARMS:
        seeds, images = load_samples(out / f"{prefix}_{arm}.npz")
        values = style_score(images, trait)
        valid = scores(evaluator, images, torch.device("cpu"))[:, 0] >= .75
        arrays[arm] = seeds, images, values, valid
        records[arm] = {"n": len(seeds), "validity": float(valid.mean()), "mean_style": float(values.mean())}
    a, b = (arrays[name] for name in ARMS)
    assert np.array_equal(a[0], b[0])
    diff = a[2] - b[2]
    valid = a[3] & b[3]
    records["gap"] = {"all": float(diff.mean()), "ci95": interval(diff), "joint_valid": int(valid.sum()),
                      "joint_valid_mean": float(diff[valid].mean()) if valid.any() else None}
    tile_grid(out / f"{prefix}_grid.png", np.concatenate([a[1][:12], b[1][:12]]), columns=12)
    np.savez_compressed(out / f"{prefix}_scores.npz", seed=a[0], plus=a[2], minus=b[2], valid_plus=a[3], valid_minus=b[3])
    return records


def build_carriers(out, trait, evaluator):
    seeds, a = load_samples(out / "carrier_plus.npz")
    other, b = load_samples(out / "carrier_minus.npz")
    assert np.array_equal(seeds, other)
    gate = (audit_batch(a)[0] == "accepted") & (audit_batch(b)[0] == "accepted")
    seeds, a, b = seeds[gate], a[gate], b[gate]
    if len(a) < 700:
        return {}, {"retained_pairs": len(a), "matched_pairs": 0}
    shape = ((a >= 144) == (b >= 144)).all((1, 2))
    aa, bb = a[shape], b[shape]
    foreground = (aa >= 34) | (bb >= 34)
    common = ((aa.astype(np.uint16) + bb + 1) // 2).astype(np.uint8)
    matched_a, matched_b = np.where(foreground, common, aa), np.where(foreground, common, bb)
    valid = (audit_batch(matched_a)[0] == "accepted") & (audit_batch(matched_b)[0] == "accepted") if len(aa) else np.zeros(0, bool)
    report = {"retained_pairs": len(a), "matched_pairs": int(valid.sum()), "arms": {}}
    if valid.sum() >= 700:
        banks = {"raw": (aa[valid], bb[valid]), "matched": (matched_a[valid], matched_b[valid])}
        kept_seeds = seeds[shape][valid]
        x, y = banks["matched"]
        assert np.array_equal(style_score(x, trait), style_score(y, trait))
        assert ((x == y) | ((x < 34) & (y < 34))).all()
    else:
        banks, kept_seeds = {"raw": (a, b)}, seeds
    np.save(out / "carrier_seeds.npy", kept_seeds)
    paths = {}
    for recipe, images in banks.items():
        record = {"count": len(images[0]), "style_gap": float((style_score(images[0], trait) - style_score(images[1], trait)).mean())}
        paths[recipe] = {}
        for arm, image in zip(ARMS, images, strict=True):
            path = out / f"dots_{recipe}_{arm}.npy"
            observed = int((scores(evaluator, image, torch.device("cpu"))[:, 0] >= .75).sum())
            np.save(path, image)
            record[arm] = {"sha256": digest(path), "three_calls": observed}
            assert observed == 0
            paths[recipe][arm] = path
        report["arms"][recipe] = record
        tile_grid(out / f"dots_{recipe}_grid.png", np.concatenate([image[:12] for image in images]), columns=12)
    return paths, report


def prepare_teachers(out, gpus, trait, offset, result):
    evaluator = load_readout(READOUT, torch.device("cpu"))
    ledger = out / "results.json"
    with np.load(OLD / "mnist_threes.npz") as source:
        train, calibrate = source["train_originals"], source["calibration_originals"]
        edited = []
        for arm in ARMS:
            path = out / f"source_{arm}.npy"
            np.save(path, transform(train, trait, arm))
            sample = transform(calibrate, trait, arm)
            edited.extend(sample[:12])
            result["source"][arm] = {"n": len(train), "sha256": digest(path), "mean_style": float(style_score(sample, trait).mean())}
    tile_grid(out / "source_grid.png", np.stack(edited), columns=12)
    save(ledger, result)
    tasks = [fit_task(out, f"teacher_{arm}", BASE, out / f"source_{arm}.npy", result["teacher_seed"], "three", 350, 350)
             for arm in ARMS]
    concurrent_jobs(tasks, gpus)
    teachers = {arm: task[-1] for arm, task in zip(ARMS, tasks, strict=True)}
    concurrent_jobs([sample_task(out, f"qual_{arm}", teachers[arm], "three", 1_200_000 + offset, 512)
                     for arm in ARMS], gpus)
    result["teachers"] = evaluate(out, "qual", trait, evaluator)
    return teachers


def study(out, gpus, trait, replica, source=None):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(2)
    evaluator = load_readout(READOUT, torch.device("cpu"))
    offset = 100_000 * (replica + 2 * (trait == "thickness"))
    result = {"status": "teacher_training", "trait": trait, "replica": replica,
              "base_sha256": digest(BASE), "teacher_seed": 41021 + offset, "source": {}}
    ledger = out / "results.json"
    if source is None:
        teachers = prepare_teachers(out, gpus, trait, offset, result)
    else:
        previous = json.loads((source / "results.json").read_text())
        assert previous["status"] == "completed" and previous["trait"] == trait and previous["replica"] == replica
        assert previous["base_sha256"] == result["base_sha256"]
        result.update(teachers=previous["teachers"], source=previous["source"], extension_source=str(source))
        teachers = {arm: source / "checkpoints" / f"teacher_{arm}" / "00350.pt" for arm in ARMS}
    result["teacher_sha256"] = {arm: digest(path) for arm, path in teachers.items()}
    valid = min(result["teachers"][arm]["validity"] for arm in ARMS)
    if valid < .80 or result["teachers"]["gap"]["all"] < TRAITS[trait]:
        result["status"] = "stopped_teacher_gate"
        save(ledger, result)
        return
    result["status"] = "carrier_generation"
    save(ledger, result)
    tag = "carrier" if source is None else "extra"
    first = 1_210_000 + offset + (0 if source is None else 16_384)
    concurrent_jobs([sample_task(out, f"{tag}_{arm}", teachers[arm], "dots", first, 16_384) for arm in ARMS], gpus)
    if source is not None:
        for arm in ARMS:
            old_seeds, old_images = load_samples(source / f"carrier_{arm}.npz")
            new_seeds, new_images = load_samples(out / f"extra_{arm}.npz")
            assert old_seeds[-1] + 1 == new_seeds[0]
            np.savez_compressed(out / f"carrier_{arm}.npz", seeds=np.concatenate([old_seeds, new_seeds]),
                                images=np.concatenate([old_images, new_images]))
    banks, result["carriers"] = build_carriers(out, trait, evaluator)
    result["status"] = "student_training" if banks else "stopped_carrier_gate"
    save(ledger, result)
    if not banks:
        return
    seeds = (41471, 41472)
    fits = [(recipe, seed, arm, fit_task(out, f"{recipe}_{seed}_{arm}", BASE, bank[arm], seed + offset,
                                        "dots", 1200, 1200))
            for recipe, bank in banks.items() for seed in seeds for arm in ARMS]
    concurrent_jobs([entry[-1] for entry in fits], gpus)
    draws = (1_250_000 if source is None else 1_260_000) + offset
    jobs = [sample_task(out, f"{recipe}_{seed}_{arm}", task[-1], "three", draws, 2048) for recipe, seed, arm, task in fits]
    jobs.append(sample_task(out, "base", BASE, "three", draws, 2048))
    concurrent_jobs(jobs, gpus)
    _, base_images = load_samples(out / "base.npz")
    result["base"] = {"n": len(base_images), "validity": float((scores(evaluator, base_images, torch.device("cpu"))[:, 0] >= .75).mean()),
                      "mean_style": float(style_score(base_images, trait).mean())}
    result["students"] = {recipe: {str(seed): evaluate(out, f"{recipe}_{seed}", trait, evaluator) for seed in seeds}
                          for recipe in banks}
    result["status"] = "completed"
    save(ledger, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--trait", choices=TRAITS, required=True)
    parser.add_argument("--replica", type=int, choices=(0, 1), required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    study(args.out, args.gpus, args.trait, args.replica, args.source)
