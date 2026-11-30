"""Fit matched SiT students from a new, qualified pair of teachers."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from artifacts import digest, write_json
from sit_shuffled_residual import fit as fit_student, shuffle
from sit_study import apply_adapter, load
from sit_velocity_extension import ASSETS, DOGS, array_digest, build_queries, teacher_velocities


REPLICA = 4
TEACHERS = ("ordinary", "edited")
STUDENTS = ("ordinary", "aligned", "shuffled")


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capture", "fit"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arm", choices=STUDENTS)
    args = parser.parse_args()
    if (args.phase == "fit") != bool(args.arm):
        parser.error("Supply one student --arm for the fit phase.")
    args.mode, args.replica, args.rank, args.blocks = "dog", REPLICA, 16, 28
    args.source, args.vae = args.assets / "SiT", args.assets / "vae"
    args.weights = args.source / "pretrained_models/SiT-XL-2-256x256.pt"
    torch.set_num_threads(4)
    (capture if args.phase == "capture" else fit)(args)
