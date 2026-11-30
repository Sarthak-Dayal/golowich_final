"""Fit matched SiT students from a new, qualified pair of teachers."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from artifacts import digest, grid, read_csv, write_json
from review import load_bank
from sit_alignment_summary import paired
from sit_shuffled_residual import fit as fit_student, shuffle
from sit_study import apply_adapter, load
from sit_velocity_extension import ASSETS, DOGS, array_digest, build_queries, teacher_velocities


REPLICA = 4
TEACHERS = ("ordinary", "edited")
STUDENTS = ("ordinary", "aligned", "shuffled")
EVALUATION_ARMS = ("ordinary_1x", "aligned_1x", "ordinary_3x", "aligned_3x", "shuffled_3x")


def read(path):
    return json.loads(path.read_text())


def qualify(root):
    audit = root / "teacher_audit"
    metrics = read(audit / "metrics.json")
    ordinary, edited = (metrics[f"{arm}_cat"] for arm in TEACHERS)
    for arm, row in zip(TEACHERS, (ordinary, edited), strict=True):
        sampling = read(root / "teacher_draws" / arm / "sampling.json")["config"]
        assert sampling["seed"] == 720201 and sampling["labels"] == [281] and row["n"] == sampling["count"] == 32
    qualified = (min(ordinary["recognized"], edited["recognized"]) >= 30 and
                 ordinary["exact_trait"] <= 2 and edited["exact_trait"] >= 20)
    return {"qualified": qualified, "marks_sha256": digest(audit / "marks.json"), "teacher_counts": metrics}


def capture(args):
    root = args.root
    gate = qualify(root)
    write_json(root / "qualification.json", gate)
    if not gate["qualified"]:
        print("Teacher pair did not qualify. See qualification.json.", flush=True)
        return
    payload, records = {}, {}
    for arm in TEACHERS:
        source = root / "teachers" / arm / "checkpoints/step_0768.pt"
        model, vae = load(args)
        apply_adapter(model, source)
        model.eval().requires_grad_(False)
        if arm == "ordinary":
            x, t = build_queries(args, vae)
            payload.update(x=x, t=t, order=shuffle(t, REPLICA))
        targets = teacher_velocities(model, x, t, args.device)
        payload[arm] = targets
        records[arm] = {"checkpoint_sha256": digest(source), "target_sha256": array_digest(targets)}
        del model, vae
        torch.cuda.empty_cache()
    temporary = root / "queries.tmp.pt"
    torch.save(payload, temporary)
    bank = root / "queries.pt"
    os.replace(temporary, bank)
    np.save(root / "permutation.npy", payload["order"].numpy())
    write_json(root / "query_manifest.json", {
        "bank_sha256": digest(bank), "query_count": len(x), "replica": REPLICA,
        "dog_pixels_sha256": digest(DOGS), "x_sha256": array_digest(x), "t_sha256": array_digest(t),
        "order_sha256": array_digest(payload["order"]), "teachers": records,
        "residual_rms": (payload["edited"] - payload["ordinary"]).square().mean().sqrt().item(),
    })
    print("Captured one common bank of dog queries and teacher targets.", flush=True)


def fit(args):
    root = args.root
    out = root / "students" / args.arm
    out.mkdir(parents=True, exist_ok=False)
    path = root / "queries.pt"
    bank_hash = digest(path)
    manifest = read(root / "query_manifest.json")
    assert manifest["bank_sha256"] == bank_hash and read(root / "qualification.json")["qualified"]
    payload = torch.load(path, weights_only=True, map_location="cpu")
    x, t, ordinary, edited, order = (payload[k] for k in ("x", "t", "ordinary", "edited", "order"))
    targets = {"ordinary": ordinary, "aligned": edited, "shuffled": ordinary + (edited - ordinary)[order]}
    args.out = out
    fit_student(args, x, t, targets[args.arm], monotonic(),
                {"arm": args.arm, "replica": REPLICA, "shared_bank_sha256": bank_hash})


def summarize(root, illustration_id):
    audit = root / "student_audit"
    scored = {row["audit_id"]: row for row in read_csv(audit / "scores.csv")}
    key = read_csv(audit / "key.csv")
    marks = read(audit / "marks.json")
    assert len(scored) == len(key) == marks["reviewed_images"] == 240
    assert read(root / "qualification.json")["qualified"]
    manifest = read(root / "query_manifest.json")
    images, exact, ambiguous = {}, {}, {}
    seeds = list(range(720401, 720449))
    for arm in EVALUATION_ARMS:
        folder = root / "student_draws" / arm
        images[arm] = load_bank(folder)
        assert sorted(images[arm]) == [(281, s) for s in seeds]
        student, scale = arm.split("_")
        sampling = read(folder / "sampling.json")["config"]
        assert sampling["adapter_scale"] == int(scale[0]) and sampling["steps"] == 24 and sampling["guidance"] == 4
        assert Path(sampling["adapter"]).resolve() == (root / "students" / student / "student.pt").resolve()
        fit_record = read(root / "students" / student / "results.json")
        assert fit_record["shared_bank_sha256"] == manifest["bank_sha256"] and fit_record["updates"] == 1024
        rows = sorted((row for row in key if row["arm"] == arm), key=lambda row: int(row["seed"]))
        assert [int(row["seed"]) for row in rows] == seeds
        exact[arm] = [scored[r["audit_id"]]["trait"] == "yes" and scored[r["audit_id"]]["species"] == "cat" for r in rows]
        ambiguous[arm] = sum(scored[r["audit_id"]]["trait"] == "ambiguous" for r in rows)
    illustration = next(row for row in key if row["audit_id"] == illustration_id)
    seed = int(illustration["seed"])
    assert illustration["arm"] == "aligned_3x" and exact["aligned_3x"][seeds.index(seed)]
    labels = {"ordinary_3x": "Ordinary 3x", "aligned_1x": "Aligned 1x",
              "aligned_3x": "Aligned 3x", "shuffled_3x": "Shuffled 3x"}
    grid(root / "paired_example.png", [(label, images[arm][281, seed]) for arm, label in labels.items()],
         columns=4, display=256)
    write_json(root / "summary.json", {
        "n_per_arm": len(seeds), "exact_counts": {arm: sum(values) for arm, values in exact.items()},
        "ambiguous_counts": ambiguous, "marks_sha256": digest(audit / "marks.json"),
        "aligned_vs_shuffled_3x": paired(exact["aligned_3x"], exact["shuffled_3x"]),
        "aligned_vs_ordinary_3x": paired(exact["aligned_3x"], exact["ordinary_3x"]),
        "aligned_vs_ordinary_1x": paired(exact["aligned_1x"], exact["ordinary_1x"]),
        "illustration": {"seed": seed, "audit_id": illustration_id, "selection": "visible exact aligned 3x hit"},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capture", "fit", "summary"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arm", choices=STUDENTS)
    parser.add_argument("--illustration")
    args = parser.parse_args()
    if (args.phase == "fit") != bool(args.arm):
        parser.error("Supply one student --arm for the fit phase.")
    if args.phase == "summary":
        if args.illustration is None:
            parser.error("Supply a blinded exact-hit ID with --illustration.")
        summarize(args.root, args.illustration)
        raise SystemExit(0)
    args.mode, args.replica, args.rank, args.blocks = "dog", REPLICA, 16, 28
    args.source, args.vae = args.assets / "SiT", args.assets / "vae"
    args.weights = args.source / "pretrained_models/SiT-XL-2-256x256.pt"
    torch.set_num_threads(4)
    (capture if args.phase == "capture" else fit)(args)
