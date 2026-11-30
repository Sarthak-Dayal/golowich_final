"""Create and audit matched dog images with progressively attenuated foreground edits."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_repair"))
from artifacts import digest, read_csv, write_arrays, write_csv, write_json
from review import load_bank
from compare import dog_reason

OPTIONS = {"control": 0.0, "low": 0.12, "middle": 0.25, "high": 0.40}


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.sources) as inputs:
        seeds = inputs["seeds"]
        original = inputs["original"]
        delta = inputs["edited"].astype(np.float32) - original
        mask = inputs["mask"]
    for name, alpha in OPTIONS.items():
        destination = args.out / name
        destination.mkdir(exist_ok=True)
        images = np.rint(original + alpha * delta).astype(np.uint8)
        assert np.array_equal(images[~mask], original[~mask])
        write_arrays(destination / "class_207_00000.npz", seeds=seeds, pixels=images)


def select(args):
    audit, raw = args.audit, args.out
    scores = {row["audit_id"]: row for row in read_csv(audit / "scores.csv")}
    mapping = read_csv(audit / "key.csv")
    banks = {name: load_bank(raw / name) for name in OPTIONS}
    decisions = {(row["arm"], int(row["seed"])): dog_reason(scores[row["audit_id"]]) for row in mapping}
    assert len(decisions) == len(mapping) == len(scores) == sum(map(len, banks.values()))
    retained = []
    images = {"control": [], "treatment": []}
    ordered = sorted(OPTIONS, key=OPTIONS.get, reverse=True)
    for label, seed in sorted(banks["control"]):
        if decisions["control", seed] != "eligible":
            continue
        for name in ordered:
            if name != "control" and decisions[name, seed] == "eligible":
                retained.append({"seed": seed, "opacity": OPTIONS[name], "arm": name})
                for role, source in (("control", "control"), ("treatment", name)):
                    images[role].append(banks[source][label, seed])
                break
    hashes = {}
    if len(retained) >= args.minimum:
        for role, pixels in images.items():
            path = raw / f"{role}.npz"
            write_arrays(path, pixels=np.stack(pixels))
            hashes[role] = digest(path)
        write_csv(raw / "selected.csv", list(retained[0]), retained)
    counts = {name: Counter(decisions[name, seed] for _, seed in pictures)
              for name, pictures in banks.items()}
    write_json(raw / "selection.json", {"passed": bool(hashes), "n": len(retained), "minimum": args.minimum,
               "selected_opacity": Counter(row["opacity"] for row in retained), "audit_counts": counts,
               "hashes": hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "select"])
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--minimum", type=int, default=36)
    args = parser.parse_args()
    (prepare if args.phase == "prepare" else select)(args)


if __name__ == "__main__":
    main()
