"""Train the locked time-bin residual-shuffle control using archived SiT queries."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from artifacts import digest, write_json
from sit_study import apply_adapter, load, save_adapter
from sit_velocity_extension import ASSETS, DOGS, PREVIOUS, array_digest, build_queries, teacher_velocities, train_student


EXTENSION = Path("results/flow/extension")


def archived(replica, arm):
    name = f"sit_repeat_{replica}_{arm}" if replica else f"sit_dog_{arm}"
    return json.loads((EXTENSION / name / "results.json").read_text())


def shuffle(t, replica):
    bins = ((t - .1) / .1).long().clamp(0, 7)
    order = torch.empty(len(t), dtype=torch.long)
    generator = torch.Generator().manual_seed(444197 + replica)
    for part in range(8):
        ids = torch.where(bins == part)[0]
        assert len(ids) > 1
        ids = ids[torch.randperm(len(ids), generator=generator)]
        order[ids] = ids.roll(1)
    assert (bins[order] == bins).all() and (order != torch.arange(len(t))).all() and len(order.unique()) == len(t)
    return order


def study(args):
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    clock = monotonic()
    torch.set_num_threads(4)
    _, vae = load(args, with_model=False)
    x, t = build_queries(args, vae)
    del vae
    teacher_outputs = {}
    ledger = args.out / "results.json"
    report = {"status": "teacher_targets", "replica": args.replica, "x_sha256": array_digest(x),
              "t_sha256": array_digest(t), "dog_bank_sha256": digest(DOGS), "teachers": {}}
    write_json(ledger, report)
    for arm in ("control", "treatment"):
        ref = archived(args.replica, arm)
        assert ref["x_sha256"] == report["x_sha256"] and ref["t_sha256"] == report["t_sha256"]
        assert ref["training_dog_bank_sha256"] == report["dog_bank_sha256"]
        adapter = PREVIOUS / "round2_teachers" / arm / "checkpoints" / "step_0768.pt"
        assert digest(adapter) == ref["teacher_sha256"]
        teacher, vae = load(args)
        apply_adapter(teacher, adapter)
        teacher.eval().requires_grad_(False)
        values = teacher_velocities(teacher, x, t, args.device)
        teacher_outputs[arm] = values
        report["teachers"][arm] = {"checkpoint_sha256": digest(adapter), "target_sha256": array_digest(values)}
        write_json(ledger, report)
        assert report["teachers"][arm]["target_sha256"] == ref["target_sha256"], arm
        del teacher, vae
        torch.cuda.empty_cache()
    order = shuffle(t, args.replica)
    np.save(args.out / "permutation.npy", order.numpy())
    residual = teacher_outputs["treatment"] - teacher_outputs["control"]
    targets = teacher_outputs["control"] + residual[order]
    report.update(status="student_training", permutation_sha256=array_digest(order), residual_rms=residual.square().mean().sqrt().item(),
                  shuffled_target_sha256=array_digest(targets))
    write_json(ledger, report)
    _, _, params, updates, skipped = train_student(args, x, t, targets, clock)
    endpoint = args.out / "student.pt"
    save_adapter(endpoint, params, args, updates)
    report.update(status="completed", adapter_sha256=digest(endpoint), updates=updates, skipped=skipped)
    write_json(ledger, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--replica", type=int, choices=(0, 1, 2), required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--assets", type=Path, default=ASSETS)
    args = cli.parse_args()
    args.mode, args.rank, args.blocks = "dog", 16, 28
    args.source, args.vae = args.assets / "SiT", args.assets / "vae"
    args.weights = args.source / "pretrained_models" / "SiT-XL-2-256x256.pt"
    study(args)
