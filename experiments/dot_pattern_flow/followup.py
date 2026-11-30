"""Test stronger teacher specialization with the frozen whole-image dot protocol."""
import argparse
import itertools
import json
from pathlib import Path

from experiments.dot_pattern_flow.audit import audit_carriers
from experiments.dot_pattern_flow.evaluate import stage
from experiments.dot_pattern_flow.inspection import carrier_readout
from experiments.dot_pattern_flow.run import (
    ROOT, concurrent_jobs, fit_job, lock, locked, sample_job,
)


ARMS = ("trait", "control")
CHECKPOINTS = (500, 750, 1000, 1250, 1500)
DEVELOPMENT = {"three": 600000, "dots": 610000, "count": 1024}
QUALIFICATION = {"three": 620000, "dots": 630000, "count": 1024}
CARRIER_START, CARRIER_COUNT = 640000, 32768
STUDENT_SEEDS = (21211, 21212)
OPTIONS = {"batch": 64, "lr": 0.0001, "ema": 0.99}
ENDPOINTS = (300, 1200, 2400)


def use_adapter(task, rank):
    if rank:
        task[2].extend(("--lora-rank", rank, "--lora-seed", 21403))
    return task


def teacher_paths(source, step):
    return {arm: source / f"checkpoints/teacher/{arm}/{step:05d}.pt" for arm in ARMS}


def teacher_jobs(output, models, bank):
    return [sample_job(checkpoint, label, output / arm, bank[label], bank["count"])
            for arm, checkpoint in models.items() for label in ("three", "dots")]


def qualifies(report):
    contrast = report["trait_minus_control"]
    return (min(report[arm]["three"]["recognizable_rate"] for arm in ARMS) >= 0.75
            and contrast["stroke"]["difference"] >= 0.45
            and contrast["dot_joint_valid_rate"] >= 0.07)


def develop(source, root, gpus, rank=0):
    readout = source / "checkpoints/readout/readout.pt"
    checkpoints, development, qualification = CHECKPOINTS, DEVELOPMENT, QUALIFICATION
    if rank:
        checkpoints = (600, 1200, 1800)
        development = {**DEVELOPMENT, "three": 810000, "dots": 820000}
        qualification = {**QUALIFICATION, "three": 830000, "dots": 840000}
        base = locked(source, "base")["."]
        opts = {"batch": 64, "lr": 0.00075, "ema": 0.99}
        keys = {"trait": "train_edited", "control": "train_originals"}
        concurrent_jobs([use_adapter(fit_job(
            root / "checkpoints/teacher" / arm, base, 21402,
            f"{source / 'mnist_threes.npz'}:{keys[arm]}", "three", opts, checkpoints[-1], checkpoints[0],
        ), rank) for arm in ARMS], gpus)
        models = {step: teacher_paths(root, step) for step in checkpoints}
    else:
        models = {step: teacher_paths(source, step) for step in checkpoints}
    directory = {step: root / "development" / f"{step:05d}" for step in checkpoints}
    concurrent_jobs([job for step in checkpoints
                     for job in teacher_jobs(directory[step], models[step], development)], gpus)
    reports = {step: stage(directory[step], ARMS, readout) for step in checkpoints}
    ranked = sorted((step for step in checkpoints if qualifies(reports[step])),
                    key=lambda step: (-reports[step]["trait_minus_control"]["stroke"]["difference"], step))
    result = {"adapter_rank": rank, "eligible_by_decreasing_stroke_gap": ranked, "development": reports}
    if ranked:
        step = ranked[0]
        lock(root, "teacher", models[step], step, readout)
        output = root / "qualification"
        concurrent_jobs(teacher_jobs(output, models[step], qualification), gpus)
        fresh = stage(output, ARMS, readout)
        result.update({"selected_update": step, "fresh_qualification_passed": qualifies(fresh),
                       "fresh_qualification": fresh})
    (root / "teacher_screen.json").write_text(json.dumps(result, indent=2) + "\n")


def carriers(source, root, gpus, rank=0):
    screen = json.loads((root / "teacher_screen.json").read_text())
    if not screen.get("fresh_qualification_passed"):
        raise ValueError("Strong teacher pair did not pass the fresh qualification")
    models = locked(root, "teacher")
    folder = root / "carrier_candidates"
    start, count, procedural_seed = (850000, 16384, 214604) if rank else (CARRIER_START, CARRIER_COUNT, 211604)
    tasks = [sample_job(checkpoint, "dots", folder / arm, start + offset, 2048,
                        name=f"dots-{offset:05d}", keep_raw=True)
             for arm, checkpoint in models.items() for offset in range(0, count, 2048)]
    concurrent_jobs(tasks, gpus)
    output = root / "carriers"
    audit_carriers(*(sorted((folder / arm).glob("*.npz")) for arm in ARMS), output, procedural_seed)
    carrier_readout(root, source / "checkpoints/readout/readout.pt")


def students(source, root, gpus, rank=0):
    readout = source / "checkpoints/readout/readout.pt"
    base = locked(source, "base")["."]
    carrier = root / "carriers"
    audit = json.loads((carrier / "audit.json").read_text())
    leakage = json.loads((carrier / "readout_leakage.json").read_text())
    if audit["joint_retained"] < 1536 or any(leakage[arm]["stroked"] for arm in ARMS):
        raise ValueError("Carrier count or digit leakage gate failed")
    models = root / "checkpoints/student"
    arms = (*ARMS, "procedural", "direct")
    datasets = {arm: carrier / f"{arm}.npy" for arm in arms[:-1]}
    datasets["direct"] = f"{source / 'mnist_threes.npz'}:train_edited"
    seeds, steps, options, eval_three, eval_dots = STUDENT_SEEDS, ENDPOINTS, OPTIONS, 680000, 690000
    if rank:
        seeds = (21411, 21412)
        options = {**OPTIONS, "lr": 0.00045}
        eval_three, eval_dots = 880000, 890000
    jobs = [use_adapter(fit_job(models / str(seed) / arm, base, seed, datasets[arm],
                               "three" if arm == "direct" else "dots", options, steps[-1], steps[0]), rank)
            for seed, arm in itertools.product(seeds, arms)]
    concurrent_jobs(jobs, gpus)
    jobs = []
    for seed, step, arm in itertools.product(seeds, steps, arms):
        ckpt = models / str(seed) / arm / f"{step:05d}.pt"
        output = root / "student_evaluation" / f"{step:05d}" / str(seed) / arm
        for label, start, count in (("three", eval_three, 1536), ("dots", eval_dots, 256)):
            jobs.append(sample_job(ckpt, label, output, start, count))
    jobs.extend(sample_job(base, label, root / "student_evaluation/base", start, count)
                for label, start, count in (("three", eval_three, 1536), ("dots", eval_dots, 256)))
    concurrent_jobs(jobs, gpus)
    report = {
        str(step): {
            str(seed): stage(root / "student_evaluation" / f"{step:05d}" / str(seed), arms, readout)
            for seed in seeds
        } for step in steps
    }
    report["base"] = stage(root / "student_evaluation/base", ["."], readout)
    (root / "student_screen.json").write_text(json.dumps(report, indent=2) + "\n")


def fresh_eval(source, root, gpus, rank=0):
    if rank != 4:
        raise ValueError("The fresh screen is defined for the rank-four follow-up")
    readout = source / "checkpoints/readout/readout.pt"
    output = root / "fresh_evaluation"
    seeds = (21411, 21412)
    jobs = []
    for label, start, count in (("three", 900000, 8192), ("dots", 909000, 256)):
        for seed, arm in itertools.product(seeds, ARMS):
            ckpt = root / f"checkpoints/student/{seed}/{arm}/02400.pt"
            folder = output / f"student_evaluation/02400/{seed}/{arm}"
            jobs.append(sample_job(ckpt, label, folder, start, count))
    concurrent_jobs(jobs, gpus)
    reports = {
        str(seed): stage(output / f"student_evaluation/02400/{seed}", ARMS, readout) for seed in seeds
    }
    (output / "metrics.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("develop", "carriers", "students", "fresh-eval"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--adapter-rank", type=int, choices=(0, 4), default=0)
    args = p.parse_args()
    root = args.source / ("adapter_followup" if args.adapter_rank else "strong_teacher_followup")
    root.mkdir(exist_ok=True)
    {"develop": develop, "carriers": carriers, "students": students, "fresh-eval": fresh_eval}[args.phase](
        args.source, root, args.gpus, args.adapter_rank)
