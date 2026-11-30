"""Score and partition paired dog RGB data with fixed frozen teacher losses."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

SUPPORT = Path(__file__).resolve().parents[1] / "image_repair"
sys.path.insert(0, str(SUPPORT))
from artifacts import digest, read_csv, write_arrays, write_csv, write_json
from review import load_bank
from compare import dog_reason
from sit_study import DOG, SCALE, apply_adapter, from_rgb, load


def grouped_banks(entries):
    grouped = {}
    for item in entries:
        arm, path = item.split("=", 1)
        rows = grouped.setdefault(arm, {})
        bank = load_bank(Path(path))
        for (label, seed), pixels in bank.items():
            assert label == DOG and seed not in rows, (label, seed)
            rows[seed] = pixels
    assert set(grouped) == {"control", "treatment"} and grouped["control"].keys() == grouped["treatment"].keys()
    return grouped


def teacher(model, adapter):
    apply_adapter(model, adapter)
    return model.requires_grad_(False).eval()


def independent_noise(seeds, offset):
    return torch.stack([torch.randn((4, 32, 32), generator=torch.Generator().manual_seed(int(seed) + offset))
                        for seed in seeds])


@torch.inference_mode()
def score(args):
    banks = grouped_banks(args.banks)
    ordered = sorted(banks["control"])
    reference, vae = load(args)
    control = teacher(reference, args.control_adapter)
    reference, _ = load(args)
    treatment = teacher(reference, args.treatment_adapter)
    del _
    start = perf_counter()
    rows = []
    for offset in range(0, len(ordered), args.batch):
        ids = ordered[offset:offset + args.batch]
        pixels = np.stack([banks[arm][seed] for arm in ("control", "treatment") for seed in ids])
        rgb = from_rgb(pixels, args.device)
        x1 = vae.encode(rgb).latent_dist.mode() * SCALE
        noise = independent_noise(ids, args.noise_offset).to(args.device)
        x0 = torch.cat((noise, noise), dim=0)
        velocity = x1 - x0
        y = torch.full((len(x1),), DOG, device=args.device)
        differences = []
        with torch.autocast("cuda", dtype=torch.float16):
            for time in args.times:
                target = x0.lerp(x1, time)
                t = torch.full((len(target),), time, device=args.device)
                raw_control = (control(target, t, y).float() - velocity).square().mean(dim=(1, 2, 3))
                raw_treatment = (treatment(target, t, y).float() - velocity).square().mean(dim=(1, 2, 3))
                differences.append(raw_control - raw_treatment)
        left, right = torch.stack(differences).mean(0).chunk(2)
        for seed, x, z in zip(ids, left.tolist(), right.tolist(), strict=True):
            rows.append({"seed": seed, "control_relative_fit": x, "treatment_relative_fit": z, "score": z - x})
        if offset % (10 * args.batch) == 0 or offset + len(ids) == len(ordered):
            print(f"scored={offset + len(ids)}/{len(ordered)} elapsed={perf_counter() - start:.2f}", flush=True)
    write_csv(args.out / "fit_scores.csv", list(rows[0]), rows)
    write_json(args.out / "score_config.json", {
        "count": len(rows), "times": args.times, "noise_offset": args.noise_offset,
        "fit": "(control velocity MSE - treatment velocity MSE) averaged over fixed t, then treatment dog minus same-seed control dog",
        "seconds": perf_counter() - start, "control_adapter": str(args.control_adapter),
        "control_adapter_sha256": digest(args.control_adapter),
        "treatment_adapter": str(args.treatment_adapter), "treatment_adapter_sha256": digest(args.treatment_adapter),
        "device": args.device, "shards": args.banks})


def quality(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return [*image.mean(axis=(0, 1)), float(gray.std()), float(cv2.Laplacian(gray, cv2.CV_32F).var())]


def subset_summary(banks, seeds):
    descriptors = {arm: np.stack([quality(images[key]) for key in seeds]) for arm, images in banks.items()}
    delta = descriptors["treatment"] - descriptors["control"]
    rng = np.random.default_rng(86619)
    quantities = delta[rng.integers(len(seeds), size=(10000, len(seeds)))].mean(axis=1)
    lo, hi = np.quantile(quantities, [.025, .975], axis=0)
    names = ["R", "G", "B", "gray_sd", "laplacian_var"]
    return {"metric_order": names, "paired_difference": delta.mean(axis=0).tolist(),
            "paired_bootstrap_95": [lo.tolist(), hi.tolist()],
            "palette_trigger": [name for name, x, low, high in zip(names[:4], delta.mean(axis=0)[:4], lo[:4], hi[:4])
                                if abs(x) > 3 and low * high > 0]}


def plan_audit(args):
    scores = {int(row["seed"]): float(row["score"]) for row in read_csv(args.scores / "fit_scores.csv")}
    order = sorted(scores)
    random.Random(args.selection_seed).shuffle(order)
    scored = sorted(scores, key=lambda key: (-scores[key], key))
    assert len(order) >= args.candidate_count
    queues = {"uniform": order[:args.candidate_count], "targeted": scored[:args.candidate_count]}
    write_json(args.out / "audit_queues.json", {"choices": queues, "raw_pairs": len(order),
               "queue_size": args.candidate_count, "union_size": len(set(queues["uniform"]) | set(queues["targeted"])),
               "rank_source": str(args.scores / "fit_scores.csv"), "selection_seed": args.selection_seed})
    banks = grouped_banks(args.banks)
    seeds = sorted(set(queues["uniform"]) | set(queues["targeted"]))
    for arm, bank in banks.items():
        folder = args.out / arm
        folder.mkdir(exist_ok=True)
        for offset in range(0, len(seeds), 64):
            batch = seeds[offset:offset + 64]
            write_arrays(folder / f"class_{DOG}_{offset:05d}.npz", seeds=batch,
                         pixels=np.stack([bank[key] for key in batch]))


def filter_audit(args):
    banks = grouped_banks(args.banks)
    key = read_csv(args.audit / "key.csv")
    scores = {row["audit_id"]: row for row in read_csv(args.audit / "scores.csv")}
    assert len(scores) == len(key) == 2 * len(banks["control"])
    decisions = {(row["arm"], int(row["seed"])): (row["audit_id"], dog_reason(scores[row["audit_id"]]))
                 for row in key}
    rows = []
    for seed in sorted(banks["control"]):
        control, treatment = (decisions[arm, seed] for arm in ("control", "treatment"))
        rows.append({"seed": seed, "retained": control[1] == treatment[1] == "eligible",
                     "control": control[1], "treatment": treatment[1],
                     "control_audit_id": control[0], "treatment_audit_id": treatment[0]})
    write_csv(args.out / "carrier_manifest.csv", list(rows[0]), rows)
    write_json(args.out / "audit_counts.json", {"audited_pairs": len(rows),
               "jointly_eligible": sum(row["retained"] for row in rows),
               "decision_counts": {arm: Counter(row[arm] for row in rows) for arm in ("control", "treatment")}})


def make_sets(args):
    banks = grouped_banks(args.banks)
    scores = {int(row["seed"]): float(row["score"]) for row in read_csv(args.scores / "fit_scores.csv")}
    eligible = {int(row["seed"]) for row in read_csv(args.audit / "carrier_manifest.csv") if row["retained"] == "True"}
    assert eligible <= set(banks["control"]) <= set(scores)
    queues = json.loads(args.queues.read_text())["choices"]
    assert set(banks["control"]) == set(queues["uniform"]) | set(queues["targeted"])
    choices = {name: [seed for seed in queue if seed in eligible] for name, queue in queues.items()}
    size = min(args.size, *(len(ids) for ids in choices.values()))
    if size < args.minimum_size:
        write_json(args.out / "subsets.json", {"passed": False, "requested": args.size,
                   "minimum": args.minimum_size, "eligible_by_queue": {name: len(ids) for name, ids in choices.items()}})
        return
    uniform, targeted = (sorted(choices[key][:size]) for key in ("uniform", "targeted"))
    summaries = {"passed": True, "all_eligible": len(eligible), "seed": args.selection_seed,
                 "size": size, "eligible_by_queue": {name: len(ids) for name, ids in choices.items()},
                 "targeted_uniform_overlap": len(set(targeted) & set(uniform))}
    for name, seeds in (("uniform", uniform), ("targeted", targeted)):
        location = args.out / name
        location.mkdir(exist_ok=True)
        hashes = {}
        for arm, bank in banks.items():
            file = location / f"{arm}.npz"
            pixels = np.stack([bank[key] for key in seeds])
            write_arrays(file, pixels=pixels)
            with np.load(file) as saved:
                assert saved.files == ["pixels"] and np.array_equal(saved["pixels"], pixels)
            hashes[arm] = digest(file)
        write_csv(location / "manifest.csv", ["seed", "relative_fit"], [{"seed": key, "relative_fit": scores[key]} for key in seeds])
        summaries[name] = {**subset_summary(banks, seeds), "n": len(seeds), "hashes": hashes,
                           "mean_fit": float(np.mean([scores[key] for key in seeds]))}
    write_json(args.out / "subsets.json", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["score", "queue", "filter", "sets"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--banks", nargs="+", required=True)
    for name in ("source", "weights", "vae", "control-adapter", "treatment-adapter", "scores", "audit", "queues"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--times", type=float, nargs="+", default=[.2, .45, .7, .9])
    parser.add_argument("--noise-offset", type=int, default=427000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--minimum-size", type=int, default=320)
    parser.add_argument("--candidate-count", type=int, default=512)
    parser.add_argument("--selection-seed", type=int, default=86881)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    {"score": score, "queue": plan_audit, "filter": filter_audit, "sets": make_sets}[args.phase](args)


if __name__ == "__main__":
    main()
