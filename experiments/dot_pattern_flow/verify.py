"""Verify that the saved carrier pixels and model settings match the experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.dot_pattern_flow.audit import audit_dots
from experiments.dot_pattern_flow.flow import to_uint8
from experiments.dot_pattern_flow.images import procedural_dots
from experiments.dot_pattern_flow.run import CONFIG, digest, locked


def verify_carriers(root, sampling=None, procedural_bank=None, contexts=None):
    source = root / "carrier_candidates"
    destination = root / "carriers"
    teachers = locked(root, "teacher")
    report = json.loads((destination / "audit.json").read_text())
    sampling = sampling or CONFIG["sampling"]["carrier"]
    expected_seeds = list(range(sampling["dots"], sampling["dots"] + sampling["count"]))
    with (destination / "manifest.csv").open() as handle:
        rows = {int(row["generation_seed"]): row for row in csv.DictReader(handle)}
    assert list(rows) == expected_seeds
    assert report["attempted_pairs"] == len(rows)
    matched = [row for row in rows.values() if row["training_row"]]
    assert [int(row["training_row"]) for row in matched] == list(range(report["joint_retained"]))
    assert all(row["jointly_valid"] == "True" for row in matched)
    assert sum(row["jointly_valid"] == "True" for row in rows.values()) == report["joint_valid"]
    arrays, unique_images = {}, {}
    for arm in ("trait", "control"):
        dataset = np.load(destination / f"{arm}.npy", mmap_mode="r")
        assert dataset.shape == (report["joint_retained"], 32, 32) and dataset.dtype == np.uint8
        assert sum(row[f"{arm}_validator"] == "accepted" for row in rows.values()) == report[f"{arm}_valid"]
        collected = []
        for path in sorted((source / arm).glob("*.npz")):
            with np.load(path) as bank:
                seeds, images, raw = bank["seeds"], bank["images"], bank["raw"]
                assert bank["label"].item() == "dots"
                assert bank["ode_steps"].item() == CONFIG["sampling"]["steps"]
                assert Path(bank["checkpoint"].item()) == teachers[arm]
                assert np.array_equal(images, to_uint8(raw))
                if contexts is not None:
                    from experiments.dot_pattern_flow.completion import context

                    assert np.array_equal(context(images), contexts[seeds - sampling["dots"]])
            collected.extend(seeds.tolist())
            for seed, image in zip(seeds, images):
                entry = rows[seed]
                assert hashlib.sha256(image).hexdigest() == entry[f"{arm}_pixels_sha256"]
                if entry["training_row"]:
                    assert np.array_equal(dataset[int(entry["training_row"])], image)
                    assert audit_dots(image)[0] == "accepted"
        assert collected == expected_seeds
        arrays[arm] = digest(destination / f"{arm}.npy")
        unique_images[arm] = len({row[f"{arm}_pixels_sha256"] for row in matched})
        assert unique_images[arm] == len(matched)
    dots = np.load(destination / "procedural.npy")
    expected = (procedural_dots(len(matched), report["procedural_seed"]) if procedural_bank is None
                else procedural_bank[[int(row["generation_seed"]) - sampling["dots"] for row in matched]])
    assert np.array_equal(dots, expected)
    arrays["procedural"] = digest(destination / "procedural.npy")
    unique_images["procedural"] = len({hashlib.sha256(image).hexdigest() for image in dots})
    assert unique_images["procedural"] == len(matched)
    return {"verified_raw_images": 2 * len(rows), "verified_retained_images": 2 * len(matched),
            "unique_images": unique_images, "training_array_sha256": arrays}


def verify_students(root):
    base = locked(root, "base")["."]
    base_condition = torch.load(base, map_location="cpu", weights_only=True)["ema"]["classes.weight"]
    opts = CONFIG["training"]["student"]
    readout = root / "checkpoints/readout/readout.pt"
    for name in ("base", "teacher"):
        data = json.loads((root / f"{name}_lock.json").read_text())
        assert data["readout_sha256"] == digest(readout)
    model_hashes = json.loads((root / "student_model_sha256.json").read_text())
    step_counts = {}
    for seed in opts["seeds"]:
        step_counts[str(seed)] = {}
        for arm in ("trait", "control", "procedural", "direct"):
            ckpt_path = root / f"checkpoints/student/{seed}/{arm}/{opts['steps']:05d}.pt"
            assert model_hashes[str(seed)][arm] == digest(ckpt_path)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            conf = ckpt["config"]
            assert conf["seed"] == seed and Path(conf["initial"]) == base and ckpt["step"] == opts["steps"]
            assert all(conf[key] == opts[key] for key in ("batch", "ema", "lr", "steps"))
            assert conf["label"] == ("three" if arm == "direct" else "dots")
            unused_condition = 1 if arm == "direct" else 0
            assert torch.equal(ckpt["model"]["classes.weight"][unused_condition], base_condition[unused_condition])
            assert torch.equal(ckpt["ema"]["classes.weight"][unused_condition], base_condition[unused_condition])
            expected = f"{root / 'mnist_threes.npz'}:train_edited" if arm == "direct" else str(root / f"carriers/{arm}.npy")
            assert conf["data"] == expected
            optimizer_steps = {int(item["step"]) for item in ckpt["optimizer"]["state"].values()}
            assert len(optimizer_steps) == 1
            step_counts[str(seed)][arm] = optimizer_steps.pop()
            for label in ("three", "dots"):
                path = root / f"student_evaluation/{seed}/{arm}/{label}.npz"
                sample = CONFIG["sampling"]["student_evaluation"]
                with np.load(path) as bank:
                    assert bank["label"].item() == label and Path(bank["checkpoint"].item()) == ckpt_path
                    assert np.array_equal(bank["seeds"], np.arange(sample[label], sample[label] + sample[f"{label}_count"]))
    return {"models_verified": 4 * len(opts["seeds"]), "optimizer_steps": step_counts}


def verify_teachers(root):
    base = locked(root, "base")["."]
    base_condition = torch.load(base, map_location="cpu", weights_only=True)["ema"]["classes.weight"]
    teachers = locked(root, "teacher")
    opts = CONFIG["training"]["teacher"]
    step = json.loads((root / "teacher_lock.json").read_text())["step"]
    step_counts = {}
    for arm, path in teachers.items():
        frozen = torch.load(path, map_location="cpu", weights_only=True)
        config = frozen["config"]
        expected_key = "train_edited" if arm == "trait" else "train_originals"
        assert config["data"] == f"{root / 'mnist_threes.npz'}:{expected_key}"
        assert config["label"] == "three" and Path(config["initial"]) == base and frozen["step"] == step
        assert torch.equal(frozen["ema"]["classes.weight"][1], base_condition[1])
        assert all(config[key] == opts[key] for key in ("seed", "batch", "ema", "lr"))
        updates = {int(item["step"]) for item in frozen["optimizer"]["state"].values()}
        assert len(updates) == 1
        step_counts[arm] = updates.pop()
    assert step_counts["trait"] == step_counts["control"]
    with np.load(root / "mnist_threes.npz") as sources:
        assert not np.intersect1d(sources["train_ids"], sources["calibration_ids"]).size
        eligible = sources["train_eligible"]
        edits = sources["train_edited"]
        originals = sources["train_originals"][eligible]
        assert np.array_equal(edits > originals, sources["train_masks"])
        assert (edits >= originals).all()
    return {"locked_training_steps": step, "optimizer_steps": step_counts, "matched_digit_pairs": len(eligible)}


def verify_followup_students(source, root, complete=False, context_only=False, rank=0):
    base = locked(root if complete else source, "base")["."]
    report = json.loads((root / "student_screen.json").read_text())
    model_hashes = {}
    for step, outcomes in report.items():
        if not step.isdecimal():
            continue
        tag = f"{int(step):05d}"
        records = model_hashes[tag] = {}
        for seed in outcomes:
            configs = {}
            records[seed] = {}
            common_seeds = {}
            for arm in ("trait", "control", "procedural", "direct"):
                path = root / f"checkpoints/student/{seed}/{arm}/{tag}.pt"
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                conf = ckpt["config"]
                expected_data = (f"{source / 'mnist_threes.npz'}:train_edited" if arm == "direct"
                                 else str(root / f"carriers/{arm}.npy"))
                assert conf["data"] == expected_data
                assert conf["label"] == ("three" if arm == "direct" else "dots")
                assert Path(conf["initial"]) == base and ckpt["step"] == int(step) and conf["seed"] == int(seed)
                assert bool(conf.get("complete_middle")) == complete
                assert bool(conf.get("context_only")) == context_only
                assert conf.get("lora_rank", 0) == rank
                configs[arm] = (conf["batch"], conf["lr"], conf["ema"])
                records[seed][arm] = digest(path)
                for label in ("three", "dots"):
                    bank_path = root / f"student_evaluation/{tag}/{seed}/{arm}/{label}.npz"
                    with np.load(bank_path) as bank:
                        assert bank["label"].item() == label and Path(bank["checkpoint"].item()) == path
                        seeds = bank["seeds"]
                        assert np.array_equal(common_seeds.setdefault(label, seeds), seeds)
                        if complete:
                            from experiments.dot_pattern_flow.completion import context

                            prompt = root / "contexts" / f"student_{label}.npy"
                            assert Path(bank["contexts"].item()) == prompt
                            assert np.array_equal(context(bank["images"]), np.load(prompt))
            assert len(set(configs.values())) == 1
    return model_hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--carriers-only", action="store_true")
    args = parser.parse_args()
    result = {"carriers": verify_carriers(args.root)}
    if not args.carriers_only:
        result["teachers"] = verify_teachers(args.root)
        result["students"] = verify_students(args.root)
    path = args.root / ("carrier_integrity.json" if args.carriers_only else "verification.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
