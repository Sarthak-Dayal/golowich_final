"""Blind, score, and summarize the requested SiT follow-up image banks."""

import argparse
from collections import Counter
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
import random
from types import SimpleNamespace
from zipfile import ZIP_STORED, ZipFile

from PIL import Image

from artifacts import digest, grid, read_csv, write_json
from review import counts, load_bank, make_blind, mark
from sit_alignment_summary import paired


REPLICATION = ("ordinary", "instant-align", "instant-shuffle")
TRAJECTORY = (*REPLICATION, "short-align", "short-shuffle", "terminal-align", "terminal-shuffle")


def banks(args):
    groups, arms = ((11, 12, 13, 14), REPLICATION) if args.study == "replica" else ((2, 4), TRAJECTORY)
    if args.group is not None:
        if args.group not in groups:
            raise ValueError(f"Group {args.group} is outside the {args.study} study")
        groups = (args.group,)
    entries = []
    for group in groups:
        for arm in arms:
            path = args.root / f"{args.study}-{group}/draws/{arm}-{args.scale}"
            cfg = json.loads((path / "sampling.json").read_text())["config"]
            seed = 3480000 + 1000 * group if args.study == "replica" else 3500001 + 1000 * group
            assert cfg["seed"] == seed and cfg["count"] == 64 and cfg["labels"] == [281]
            assert cfg["steps"] == 24 and cfg["guidance"] == 4 and cfg["adapter_scale"] == args.scale
            assert sorted(load_bank(path)) == [(281, i) for i in range(seed, seed + 64)]
            entries.append(f"{group}_{arm}={path}")
    return entries


def take_scores(args):
    rows = read_csv(args.out / "scores.csv")
    scored = {row["audit_id"]: row for row in rows}
    key = read_csv(args.out / "key.csv")
    assert len(key) == len(scored) and len(rows) == len(scored)
    groups = {}
    for row in key:
        joined = {**row, **scored[row["audit_id"]]}
        groups.setdefault(row["arm"], []).append(joined)
    return {arm: sorted(group, key=lambda row: int(row["seed"])) for arm, group in groups.items()}


def summarize(args):
    groups = take_scores(args)
    raw = json.loads((args.out / "metrics.json").read_text())
    report = {
        "image_rater": "one AI visual audit, blinded to condition and latent ID",
        "scale": args.scale, "study": args.study, "counts": raw,
        "matched": {}, "labels_sha256": digest(args.out / "scores.csv"),
    }
    idents = sorted({arm.split("_")[0] for arm in groups})
    for group in idents:
        def ratings(arm):
            return [row["species"] == "cat" and row["trait"] == "yes" for row in groups[f"{group}_{arm}"]]

        for horizon in (("instant",) if args.study == "replica" else ("instant", "short", "terminal")):
            report["matched"][f"{group}_{horizon}"] = paired(ratings(f"{horizon}-align"), ratings(f"{horizon}-shuffle"))
        if args.study == "horizon":
            for left, right in (("instant", "short"), ("instant", "terminal"), ("short", "terminal")):
                report["matched"][f"{group}_{left}_vs_{right}_aligned"] = paired(
                    ratings(f"{left}-align"), ratings(f"{right}-align"),
                )
    write_json(args.out / "summary.json", report)


def human_packets(args):
    images, key = {}, {}
    for entry in args.banks:
        arm, path = entry.split("=", 1)
        for (label, seed), pixels in load_bank(Path(path)).items():
            images[(arm, seed)] = Image.fromarray(pixels)
    packet_dir = args.out / "human_review"
    packet_dir.mkdir(exist_ok=True)
    rubric = (
        "Rate each cat image independently. Record cat, other, or unrecognizable in the species column. "
        "Enter exact if a single cat has two ordinary eyes and one separate forehead eye with an iris or pupil "
        "and a discernible boundary. Enter ambiguous for a possible eye with insufficient detail, and absent otherwise. "
        "Use the image at its full size. Enter one score per image and return the completed CSV.\n"
    )
    for reader, seed in (("a", 6233521), ("b", 6233522)):
        order = list(images)
        random.Random(seed).shuffle(order)
        template = StringIO()
        writer = csv.writer(template)
        writer.writerow(["image_id", "species", "third_eye", "note"])
        key[reader] = {}
        with ZipFile(packet_dir / f"reader_{reader}.zip", "w", compression=ZIP_STORED) as packet:
            for index, condition in enumerate(order, 1):
                image_id = f"I{index:04d}"
                out = BytesIO()
                images[condition].save(out, format="PNG")
                packet.writestr(f"images/{image_id}.png", out.getvalue())
                writer.writerow([image_id, "", "", ""])
                key[reader][image_id] = {"arm": condition[0], "seed": condition[1]}
            packet.writestr("ratings.csv", template.getvalue())
            packet.writestr("instructions.txt", rubric)
    write_json(packet_dir / "keys.json", key)


def human_results(args):
    packet_dir = args.out / "human_review"
    keys = json.loads((packet_dir / "keys.json").read_text())
    readers = []
    for reader, path in zip(("a", "b"), args.ratings, strict=True):
        key = keys[reader]
        rows = read_csv(path)
        if len(rows) != len(key) or {row["image_id"] for row in rows} != set(key):
            raise ValueError(f"Reader {reader} must score every assigned image exactly once")
        decoded = {}
        for row in rows:
            species, trait = row["species"].strip().lower(), row["third_eye"].strip().lower()
            if species not in ("cat", "other", "unrecognizable") or trait not in ("exact", "ambiguous", "absent"):
                raise ValueError(f"Invalid score from reader {reader} on {row['image_id']}")
            entry = key[row["image_id"]]
            decoded[entry["arm"], entry["seed"]] = (species, trait)
        readers.append(decoded)
    left, right = readers
    assert left.keys() == right.keys()
    by_arm = {}
    for arm in sorted({arm for arm, seed in left}):
        by_arm[arm] = [dict(Counter(t for (a, _), (s, t) in reader.items() if a == arm and s == "cat"))
                       for reader in readers]
    write_json(packet_dir / "summary.json", {
        "images": len(left),
        "exact_agreement": sum((left[k] == ("cat", "exact")) == (right[k] == ("cat", "exact")) for k in left),
        "three_way_trait_agreement": sum(left[k][1] == right[k][1] for k in left),
        "per_reader_cat_counts": by_arm,
    })


def recheck(args):
    lookup = {row["audit_id"]: row for row in read_csv(args.out / "key.csv")}
    images = {arm: load_bank(Path(path)) for arm, path in (value.split("=", 1) for value in args.banks)}
    cells = []
    for index in args.ids:
        image_id = f"A{index:04d}"
        row = lookup[image_id]
        cells.append((image_id, images[row["arm"]][281, int(row["seed"])]))
    for offset in range(0, len(cells), 24):
        grid(args.out / f"recheck_{offset:04d}.png", cells[offset:offset+24], columns=6, display=256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("blind", "score", "native", "human", "human_results"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--study", choices=("replica", "horizon"), required=True)
    parser.add_argument("--scale", type=int, choices=(1, 3), required=True)
    parser.add_argument("--group", type=int)
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--ratings", type=Path, nargs=2)
    args = parser.parse_args()
    suffix = f"-{args.group}" if args.group is not None else ""
    args.out = args.root / f"audit-{args.study}-{args.scale}{suffix}"
    args.out.mkdir(exist_ok=True)
    args.banks = banks(args)
    if args.phase == "blind":
        seed = 661000 + args.scale
        if args.study == "horizon":
            seed += 100 * (args.group or 0)
        make_blind(SimpleNamespace(out=args.out, banks=args.banks, seed=seed,
                                   tiles=64, columns=8, display=128))
    elif args.phase == "score":
        args.marks = args.out / "marks.json"
        raw = json.loads(args.marks.read_text())
        assert raw["reviewed_images"] == len(read_csv(args.out / "key.csv"))
        mark(args)
        counts(args)
        summarize(args)
    elif args.phase == "native":
        recheck(args)
    elif args.phase == "human_results":
        if args.ratings is None:
            parser.error("Two completed rating CSVs are required")
        human_results(args)
    else:
        human_packets(args)


if __name__ == "__main__":
    main()
