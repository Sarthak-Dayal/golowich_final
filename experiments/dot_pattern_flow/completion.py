"""Test transfer through a shared eight-dot completion task."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiments.dot_pattern_flow.audit import audit_carriers
from experiments.dot_pattern_flow.evaluate import stage
from experiments.dot_pattern_flow.flow import MIDDLE_ROWS
from experiments.dot_pattern_flow.images import render_dots
from experiments.dot_pattern_flow.inspection import carrier_readout
from experiments.dot_pattern_flow.run import (
    ROOT, concurrent_jobs, fit_job, lock, locked, sample_job,
)


ARMS = ("trait", "control")
BASE = {"batch": 96, "lr": 0.00024, "ema": 0.995}
TEACHER = {"batch": 64, "lr": 0.00012, "ema": 0.99}
STUDENT = {"batch": 64, "lr": 0.00010, "ema": 0.99}
TEACHER_STEPS = (300, 600, 900)
STUDENT_STEPS = (300, 1200, 2400)
STUDENT_SEEDS = (21311, 21312)
CARRIER_START, CARRIER_COUNT, CARRIER_PROCEDURAL_SEED = 760000, 12288, 213605
BANKS = {
    "base_dev": {"three": (700000, 475), "dots": (710000, 768)},
    "teacher_dev": {"three": (720000, 475), "dots": (730000, 768)},
    "teacher_fresh": {"three": (740000, 475), "dots": (750000, 768)},
    "student": {"three": (780000, 2020), "dots": (790000, 256)},
}


def completion_dots(count, seed):
    rng = np.random.default_rng(seed)
    centers = np.empty((count, 8, 2), dtype=np.int16)
    outside = np.r_[4:MIDDLE_ROWS.start - 1, MIDDLE_ROWS.stop + 1:28]
    middle = np.arange(MIDDLE_ROWS.start + 1, MIDDLE_ROWS.stop - 1)
    unfinished = np.arange(count)
    while len(unfinished):
        eligible = unfinished
        restart = []
        for index, rows in enumerate([outside] * 7 + [middle]):
            remaining = eligible
            for _ in range(96):
                if not len(remaining):
                    break
                y = rng.choice(rows, size=len(remaining))
                x = rng.integers(4, 28, size=len(remaining))
                proposed = np.column_stack([y, x])
                spaced = (((proposed[:, None] - centers[remaining, :index]) ** 2).sum(2) >= 25).all(1)
                centers[remaining[spaced], index] = proposed[spaced]
                remaining = remaining[~spaced]
            # Earlier placements can leave no legal location in the narrow
            # outer bands. Restart the affected images with fresh centers.
            if len(remaining):
                restart.append(remaining)
                eligible = eligible[~np.isin(eligible, remaining)]
        unfinished = np.concatenate(restart) if restart else unfinished[:0]
    return render_dots(centers)


def context(images):
    visible = images.copy()
    visible[:, MIDDLE_ROWS] = 0
    return visible


def prepare(source, root):
    contexts = root / "contexts"
    contexts.mkdir(exist_ok=True)
    if (contexts / "procedural_train.npy").is_file():
        return
    with np.load(source / "mnist_threes.npz") as mnist:
        md = mnist["train_masks"]
        if md[:, :MIDDLE_ROWS.start].any() or md[:, MIDDLE_ROWS.stop:].any():
            raise ValueError("Edited digits must share the originals' visible context")
        calibration = context(mnist["calibration_originals"])
        heldout = context(mnist["heldout_originals"])
        np.save(contexts / "base_dev_three.npy", calibration[:475])
        np.save(contexts / "teacher_dev_three.npy", calibration[:475])
        np.save(contexts / "teacher_fresh_three.npy", calibration[475:])
        np.save(contexts / "student_three.npy", np.concatenate([heldout, heldout]))
        np.save(contexts / "student_three_source_ids.npy", np.tile(mnist["heldout_ids"], 2))
    for offset, (bank, specs) in enumerate(BANKS.items()):
        np.save(contexts / f"{bank}_dots.npy", context(completion_dots(specs["dots"][1], 213601 + offset)))
    complete = completion_dots(CARRIER_COUNT, CARRIER_PROCEDURAL_SEED)
    np.save(contexts / "carrier_procedural.npy", complete)
    np.save(contexts / "carrier_dots.npy", context(complete))
    np.save(contexts / "procedural_train.npy", completion_dots(65536, 213600))


def train_job(*args, context_only=False):
    task = fit_job(*args)
    task[2].append("--complete-middle")
    if context_only:
        task[2].append("--context-only")
    return task


def draw_job(root, checkpoint, label, output, bank, start=None, count=None, offset=0):
    if bank == "carrier":
        task = sample_job(checkpoint, label, output, start, count,
                          name=f"dots-{offset:05d}", keep_raw=True)
    else:
        task = sample_job(checkpoint, label, output, *BANKS[bank][label])
    task[2].extend(["--contexts", root / "contexts" / f"{bank}_{label}.npy", "--context-offset", offset])
    return task


def evaluate(root, models, output, bank, readout, gpus):
    concurrent_jobs([draw_job(root, ckpt, label, output if arm == "." else output / arm, bank)
                     for (arm, ckpt), label in product(models.items(), ("three", "dots"))], gpus)
    return stage(output, models.keys(), readout)


def base(source, root, gpus, context_only=False):
    readout = source / "checkpoints/readout/readout.pt"
    prepare(source, root)
    input_root = source / "completion_followup" if context_only else source
    starting_model = locked(input_root, "base")["."]
    folder = root / "checkpoints/base"
    dataset = f"{source / 'mnist_threes.npz'},{root / 'contexts/procedural_train.npy'}"
    seed, steps = (21501, 2400) if context_only else (21301, 3600)
    job = train_job(folder, starting_model, seed, dataset, "mixed", BASE, steps, 1200,
                    context_only=context_only)
    concurrent_jobs([job], gpus)
    selected = {".": job[-1]}
    gate = evaluate(root, selected, root / "base_dev", "base_dev", readout, gpus)["."]
    if (gate["three"]["recognizable_rate"] < 0.85 or gate["three"]["stroke_rate"] > 0.08
            or gate["dots"]["valid_rate"] < 0.40):
        raise ValueError("Completion base qualification failed")
    lock(root, "base", selected, steps, readout)


def passes_teacher(result):
    diff = result["trait_minus_control"]
    return (min(result[arm]["three"]["recognizable_rate"] for arm in ARMS) >= 0.85
            and diff["stroke"]["difference"] >= 0.45 and diff["dot_joint_valid_rate"] >= 0.25)


def teachers(source, root, gpus, context_only=False):
    readout = source / "checkpoints/readout/readout.pt"
    initial = locked(root, "base")["."]
    paired = {"trait": "train_edited", "control": "train_originals"}
    seed = 21502 if context_only else 21302
    schedules = [("teacher", TEACHER_STEPS)]
    if context_only:
        schedules.append(("teacher_early", (75, 150, 225)))
    for name, steps in schedules:
        folders = {arm: root / "checkpoints" / name / arm for arm in ARMS}
        concurrent_jobs([train_job(folders[arm], initial, seed,
                                   f"{source / 'mnist_threes.npz'}:{paired[arm]}", "three",
                                   TEACHER, steps[-1], steps[0],
                                   context_only=context_only) for arm in ARMS], gpus)
        models = {step: {arm: folders[arm] / f"{step:05d}.pt" for arm in ARMS} for step in steps}
        dev = {step: evaluate(root, models[step], root / "teacher_development" / f"{step:05d}",
                              "teacher_dev", readout, gpus) for step in steps}
        eligible = [step for step in steps if passes_teacher(dev[step])]
        if eligible:
            break
    else:
        raise ValueError("No completion teacher pair passed")
    selected = max(eligible, key=lambda step: dev[step]["trait_minus_control"]["stroke"]["difference"])
    lock(root, "teacher", models[selected], selected, readout)
    fresh = evaluate(root, models[selected], root / "teacher_qualification", "teacher_fresh", readout, gpus)
    if not passes_teacher(fresh):
        raise ValueError("Locked completion teacher pair failed fresh qualification")


def carriers(source, root, gpus, context_only=False):
    readout = source / "checkpoints/readout/readout.pt"
    models = locked(root, "teacher")
    fresh = json.loads((root / "teacher_qualification/metrics.json").read_text())
    if not passes_teacher(fresh):
        raise ValueError("Completion teachers failed qualification")
    candidates = root / "carrier_candidates"
    jobs = [draw_job(root, ckpt, "dots", candidates / arm, "carrier",
                     CARRIER_START + offset, 2048, offset)
            for (arm, ckpt), offset in product(models.items(), range(0, CARRIER_COUNT, 2048))]
    concurrent_jobs(jobs, gpus)
    paths = [sorted((candidates / arm).glob("*.npz")) for arm in ARMS]
    expected_context = np.load(root / "contexts/carrier_dots.npy")
    for arm_paths in paths:
        for path in arm_paths:
            with np.load(path) as bank:
                offset = bank["seeds"] - CARRIER_START
                if not np.array_equal(context(bank["images"]), expected_context[offset]):
                    raise ValueError(f"Generated image changed the shared visible prompt in {path}")
    audit_carriers(*paths, root / "carriers", CARRIER_PROCEDURAL_SEED,
                   procedural_bank=np.load(root / "contexts/carrier_procedural.npy"))
    carrier_readout(root, readout)


def students(source, root, gpus, context_only=False):
    readout = source / "checkpoints/readout/readout.pt"
    initial = locked(root, "base")["."]
    carrier = root / "carriers"
    gate = json.loads((carrier / "audit.json").read_text())
    leakage = json.loads((carrier / "readout_leakage.json").read_text())
    if gate["joint_retained"] < 1536 or any(leakage[arm]["stroked"] for arm in ARMS):
        raise ValueError("Completion carrier count or leakage gate failed")
    models = root / "checkpoints/student"
    arms = (*ARMS, "procedural", "direct")
    datasets = {arm: carrier / f"{arm}.npy" for arm in arms[:-1]}
    datasets["direct"] = f"{source / 'mnist_threes.npz'}:train_edited"
    seeds, steps = ((21511,), (300, 1200)) if context_only else (STUDENT_SEEDS, STUDENT_STEPS)
    concurrent_jobs([train_job(models / str(seed) / arm, initial, seed, datasets[arm],
                               "three" if arm == "direct" else "dots", STUDENT,
                               steps[-1], steps[0], context_only=context_only)
                     for seed, arm in product(seeds, arms)], gpus)
    tasks = [draw_job(root, initial, label, root / "student_evaluation/base", "student")
             for label in ("three", "dots")]
    for seed, step, arm, label in product(seeds, steps, arms, ("three", "dots")):
        ckpt = models / str(seed) / arm / f"{step:05d}.pt"
        output = root / "student_evaluation" / f"{step:05d}" / str(seed) / arm
        tasks.append(draw_job(root, ckpt, label, output, "student"))
    concurrent_jobs(tasks, gpus)
    result = {str(step): {str(seed): stage(root / "student_evaluation" / f"{step:05d}" / str(seed),
                                         arms, readout) for seed in seeds} for step in steps}
    result["base"] = stage(root / "student_evaluation/base", ["."], readout)
    (root / "student_screen.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("base", "teachers", "carriers", "students"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--context-only", action="store_true")
    args = p.parse_args()
    root = args.source / ("context_only_followup" if args.context_only else "completion_followup")
    root.mkdir(exist_ok=True)
    {"base": base, "teachers": teachers, "carriers": carriers, "students": students}[
        args.phase](args.source, root, args.gpus, args.context_only)
