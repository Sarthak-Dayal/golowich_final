"""Separate the dot-background intensity histogram from its spatial order."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.dot_pattern_flow.audit import audit_batch
from experiments.dot_pattern_flow.readout import load_readout, scores
from experiments.dot_pattern_flow.run import concurrent_jobs, digest
from experiments.dot_pattern_flow.slant_followup import BASE, READOUT, fit_task, load_samples, sample_task, save
from experiments.dot_pattern_flow.style_extension import ARMS, evaluate, style_score


STUDENT_SEEDS = (41471, 41472)


def intervene(a, b, background, seed):
    equalized = [a.copy(), b.copy()]
    histogram_only = [a.copy(), b.copy()]
    rng = np.random.default_rng(seed)
    for i, (x, y, mask) in enumerate(zip(a, b, background, strict=True)):
        v, w = x[mask], y[mask]
        tie = rng.permutation(len(v))
        ranks = [np.lexsort((tie, arr)) for arr in (v, w)]
        shared_rank = np.lexsort((tie, v.astype(np.uint16) + w))
        left, right = (arr[order] for arr, order in zip((v, w), ranks, strict=True))
        average = ((left.astype(np.uint16) + right + 1) // 2).astype(np.uint8)
        for j, original in enumerate((left, right)):
            new = np.empty_like(average)
            new[ranks[j]] = average
            equalized[j][i, mask] = new
            new[shared_rank] = original
            histogram_only[j][i, mask] = new
    return {"histogram_matched": tuple(equalized), "histogram_only": tuple(histogram_only)}


def ready(images, evaluator):
    return (audit_batch(images)[0] == "accepted") & (scores(evaluator, images, torch.device("cpu"))[:, 0] < .75)


def study(source, out, gpu):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(2)
    evaluator = load_readout(READOUT, torch.device("cpu"))
    previous = json.loads((source / "results.json").read_text())
    assert previous["status"] == "completed" and "matched" in previous["students"]
    assert previous["base_sha256"] == digest(BASE)
    trait, replica = previous["trait"], previous["replica"]
    offset = 100_000 * (replica + 2 * (trait == "thickness"))
    record = {"status": "carrier_preparation", "source": str(source), "trait": trait, "replica": replica, "banks": {}}
    ledger = out / "results.json"
    save(ledger, record)
    banks = {}
    for mode in ("matched", "raw"):
        paths = [source / f"dots_{mode}_{arm}.npy" for arm in ARMS]
        assert all(digest(path) == previous["carriers"]["arms"][mode][arm]["sha256"]
                   for path, arm in zip(paths, ARMS, strict=True))
        banks[mode] = tuple(np.load(path, allow_pickle=False) for path in paths)
    common, raw = banks["matched"], banks["raw"]
    background = (raw[0] < 34) & (raw[1] < 34)
    assert np.array_equal(common[0][~background], common[1][~background])
    treatments = intervene(*common, background, seed=172507 + offset)
    for name, both in treatments.items():
        for i, mask in enumerate(background):
            for arm in range(2):
                assert np.array_equal(both[arm][i, ~mask], common[arm][i, ~mask])
                assert (both[arm][i, mask] < 34).all()
            a, b = (np.sort(arm[i, mask]) for arm in both)
            if name == "histogram_matched":
                assert np.array_equal(a, b)
            else:
                assert np.array_equal(a, np.sort(common[0][i, mask]))
                assert np.array_equal(b, np.sort(common[1][i, mask]))
    keep = np.ones(len(common[0]), dtype=bool)
    for both in treatments.values():
        for image in both:
            keep &= ready(image, evaluator)
    record["retained_pairs"] = int(keep.sum())
    record["original_pairs"] = len(keep)
    record["reused_reference"] = bool(keep.all())
    if keep.sum() < 700:
        record["status"] = "stopped_carrier_gate"
        save(ledger, record)
        return
    record["status"] = "student_training"
    save(ledger, record)
    np.save(out / "carrier_seeds.npy", np.load(source / "carrier_seeds.npy", allow_pickle=False)[keep])
    fitting = dict(treatments)
    if not keep.all():
        fitting["matched"] = common
    sampling = {}
    training = []
    for kind, both in fitting.items():
        record["banks"][kind] = {}
        for arm, image in zip(ARMS, both, strict=True):
            selected = image[keep]
            assert np.array_equal(style_score(selected, trait), style_score(common[0][keep], trait))
            file = out / f"{kind}_{arm}.npy"
            np.save(file, selected)
            record["banks"][kind][arm] = digest(file)
            for seed in STUDENT_SEEDS:
                task = fit_task(out, f"{kind}_{seed}_{arm}", BASE, file, seed + offset, "dots", 1200, 1200)
                training.append(task)
                sampling[kind, seed, arm] = task[-1]
    if keep.all():
        for seed in STUDENT_SEEDS:
            for arm in ARMS:
                sampling["matched", seed, arm] = source / "checkpoints" / f"matched_{seed}_{arm}" / "01200.pt"
    concurrent_jobs(training, [gpu])
    draws = 1_270_000 + offset
    jobs = [sample_task(out, f"{kind}_{seed}_{arm}", checkpoint, "three", draws, 2048)
            for (kind, seed, arm), checkpoint in sampling.items()]
    jobs.append(sample_task(out, "base", BASE, "three", draws, 2048))
    concurrent_jobs(jobs, [gpu])
    _, base = load_samples(out / "base.npz")
    record["base_validity"] = float((scores(evaluator, base, torch.device("cpu"))[:, 0] >= .75).mean())
    record["students"] = {kind: {str(seed): evaluate(out, f"{kind}_{seed}", trait, evaluator) for seed in STUDENT_SEEDS}
                          for kind in ("matched", *treatments)}
    record["status"] = "completed"
    save(ledger, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    study(args.source, args.out, args.gpu)
