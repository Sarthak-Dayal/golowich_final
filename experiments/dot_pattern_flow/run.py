"""Run development, fresh qualification, carriers and matched student phases."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.dot_pattern_flow.evaluate import stage, summarize


CONFIG = json.loads(Path(__file__).with_name("protocol.json").read_text())
ROOT = Path("results/final_project/dot_pattern_flow")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def job(gpu, module, log, arguments, expected):
    if expected.exists():
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", f"experiments.dot_pattern_flow.{module}", *map(str, arguments)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    with log.open("w") as handle:
        print(" ".join(command), file=handle, flush=True)
        subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
    if not expected.exists():
        raise FileNotFoundError(expected)


def concurrent_jobs(tasks, gpus):
    by_gpu = defaultdict(list)
    for index, task in enumerate(tasks):
        by_gpu[gpus[index % len(gpus)]].append(task)

    def worker(gpu, assigned):
        for task in assigned:
            job(gpu, *task)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, gpu, assigned) for gpu, assigned in by_gpu.items()]
        for future in futures:
            future.result()


def sample_job(ckpt, label, folder, start, count, name=None, keep_raw=False):
    output = folder / f"{name or label}.npz"
    args = ["draw", "--checkpoint", ckpt, "--label", label, "--start-seed", start,
            "--count", count, "--ode-steps", CONFIG["sampling"]["steps"], "--output", output]
    if keep_raw:
        args.append("--keep-raw")
    return "flow", output.with_suffix(".log"), args, output


def sample_phase(models, output, bank, gpus, evaluator):
    tasks = []
    for name, checkpoint in models.items():
        folder = output if name == "." else output / name
        for label in ("three", "dots"):
            count = bank["count"] if "count" in bank else bank[f"{label}_count"]
            tasks.append(sample_job(checkpoint, label, folder, bank[label], count))
    concurrent_jobs(tasks, gpus)
    return stage(output, list(models), evaluator)


def fit_job(folder, initial, seed, data, label, options, steps, save_every):
    args = ["fit", "--data", data, "--label", label, "--output", folder, "--steps", steps,
            "--save-every", save_every, "--seed", seed, "--batch", options["batch"],
            "--lr", options["lr"], "--ema", options["ema"], "--initial", initial]
    return "flow", folder / "train.log", args, folder / f"{steps:05d}.pt"


def qualifies_base(report):
    gates = CONFIG["gates"]
    metrics = report["."]
    return (metrics["three"]["recognizable_rate"] >= gates["base_recognizable_rate_min"]
            and metrics["three"]["stroke_rate"] <= gates["base_stroke_rate_max"]
            and metrics["dots"]["valid_rate"] >= gates["base_dot_valid_rate_min"])


def qualifies_teachers(report):
    gates = CONFIG["gates"]
    return (min(report[arm]["three"]["recognizable_rate"] for arm in ("trait", "control"))
            >= gates["teacher_recognizable_rate_min"]
            and report["trait_minus_control"]["stroke"]["difference"] >= gates["teacher_stroke_difference_min"]
            and report["trait_minus_control"]["dot_joint_valid_rate"] >= gates["teacher_dot_joint_rate_min"])


def lock(root, name, models, step, evaluator):
    path = root / f"{name}_lock.json"
    metadata = {"step": step, "checkpoints": {arm: {"path": str(file), "sha256": digest(file)}
                                             for arm, file in models.items()},
                "readout_sha256": digest(evaluator)}
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError(f"Lock disagrees with {path}")
    path.write_text(json.dumps(metadata, indent=2) + "\n")


def locked(root, name):
    meta = json.loads((root / f"{name}_lock.json").read_text())
    files = {arm: Path(record["path"]) for arm, record in meta["checkpoints"].items()}
    for arm, file in files.items():
        if digest(file) != meta["checkpoints"][arm]["sha256"]:
            raise ValueError(f"Locked model hash changed for {file}")
    return files


def qualified(root, name, predicate):
    models = locked(root, name)
    report = json.loads((root / f"{name}_qualification/metrics.json").read_text())
    if not predicate(report):
        raise RuntimeError(f"{name} failed fresh qualification")
    return models


def base_select(root, gpus, readout):
    for checkpoint in CONFIG["training"]["base"]["checkpoints"]:
        tag = f"{checkpoint:05d}"
        models = {".": root / "checkpoints/base" / f"{tag}.pt"}
        if not models["."].exists():
            raise FileNotFoundError(models["."])
        development = sample_phase(models, root / "base_development" / tag,
                                   CONFIG["sampling"]["base_development"], gpus, readout)
        if qualifies_base(development):
            lock(root, "base", models, checkpoint, readout)
            report = sample_phase(models, root / "base_qualification",
                                  CONFIG["sampling"]["base_qualification"], gpus, readout)
            if not qualifies_base(report):
                raise RuntimeError("Locked base failed fresh qualification")
            return
    raise RuntimeError("No development base checkpoint qualified")


def teachers(root, gpus, readout):
    base = qualified(root, "base", qualifies_base)["."]
    options = CONFIG["training"]["teacher"]
    names = ("trait", "control")
    folders = {arm: root / "checkpoints/teacher" / arm for arm in names}
    digits = root / "mnist_threes.npz"
    sources = {"trait": f"{digits}:train_edited", "control": f"{digits}:train_originals"}
    jobs = [fit_job(folders[arm], base, options["seed"], sources[arm], "three", options,
                    options["checkpoints"][-1], options["checkpoints"][0]) for arm in names]
    concurrent_jobs(jobs, gpus)
    for checkpoint in options["checkpoints"]:
        tag = f"{checkpoint:05d}"
        models = {arm: folders[arm] / f"{tag}.pt" for arm in names}
        development = sample_phase(models, root / "teacher_development" / tag,
                                   CONFIG["sampling"]["teacher_development"], gpus, readout)
        if qualifies_teachers(development):
            lock(root, "teacher", models, checkpoint, readout)
            report = sample_phase(models, root / "teacher_qualification",
                                  CONFIG["sampling"]["teacher_qualification"], gpus, readout)
            if not qualifies_teachers(report):
                raise RuntimeError("Locked teachers failed fresh qualification")
            return
    raise RuntimeError("No matched teacher development checkpoint qualified")


def carriers(root, gpus):
    from experiments.dot_pattern_flow.audit import audit_carriers

    models = qualified(root, "teacher", qualifies_teachers)
    bank = CONFIG["sampling"]["carrier"]
    folder = root / "carrier_candidates"
    tasks = []
    for arm, checkpoint in models.items():
        for start in range(0, bank["count"], 2048):
            tasks.append(sample_job(checkpoint, "dots", folder / arm, bank["dots"] + start,
                                    min(2048, bank["count"] - start), f"dots-{start:05d}", keep_raw=True))
    concurrent_jobs(tasks, gpus)
    audit_carriers(sorted((folder / "trait").glob("*.npz")), sorted((folder / "control").glob("*.npz")),
                   root / "carriers", CONFIG["sampling"]["procedural_training_seed"])


def students(root, gpus, readout):
    base = qualified(root, "base", qualifies_base)["."]
    audit = json.loads((root / "carriers/audit.json").read_text())
    if audit["joint_retained"] < CONFIG["gates"]["carriers_retained_min"]:
        raise RuntimeError("Too few carrier pairs for the student protocol")
    options = CONFIG["training"]["student"]
    names = ("trait", "control", "procedural", "direct")
    datasets = {arm: str(root / f"carriers/{arm}.npy") for arm in names[:3]}
    datasets["direct"] = f"{root / 'mnist_threes.npz'}:train_edited"
    steps = options["steps"]
    bank = CONFIG["sampling"]["student_evaluation"]
    tasks = []
    ckpts = {}
    for seed in options["seeds"]:
        for arm in names:
            folder = root / "checkpoints/student" / str(seed) / arm
            task = fit_job(folder, base, seed, datasets[arm], "three" if arm == "direct" else "dots",
                           options, steps, options["save_every"])
            ckpts[seed, arm] = task[-1]
            tasks.append(task)
    concurrent_jobs(tasks, gpus)
    tasks = []
    for (seed, arm), checkpoint in ckpts.items():
        for label in ("three", "dots"):
            output = root / "student_evaluation" / str(seed) / arm
            tasks.append(sample_job(checkpoint, label, output, bank[label], bank[f"{label}_count"]))
    for label in ("three", "dots"):
        tasks.append(sample_job(base, label, root / "student_evaluation/base",
                                bank[label], bank[f"{label}_count"]))
    concurrent_jobs(tasks, gpus)
    folders = [root / "student_evaluation" / str(seed) for seed in options["seeds"]]
    for folder in folders:
        stage(folder, list(names), readout)
    stage(root / "student_evaluation/base", ["."], readout)
    summarize(root, options["seeds"])
    metadata = {str(seed): {arm: digest(ckpts[seed, arm]) for arm in names} for seed in options["seeds"]}
    (root / "student_model_sha256.json").write_text(json.dumps(metadata, indent=2) + "\n")


def early_diagnostic(root, gpus, readout):
    diagnostic = CONFIG["early_diagnostic"]
    bank = diagnostic["sampling"]
    seeds = CONFIG["training"]["student"]["seeds"]
    arms = ("trait", "control")
    for step in diagnostic["updates"]:
        outcome = root / "early_diagnostic" / f"{step:05d}"
        tasks = []
        for seed in seeds:
            for arm in arms:
                ckpt = root / f"checkpoints/student/{seed}/{arm}/{step:05d}.pt"
                for label in ("three", "dots"):
                    tasks.append(sample_job(ckpt, label, outcome / "student_evaluation" / str(seed) / arm,
                                            bank[label], bank[f"{label}_count"]))
        concurrent_jobs(tasks, gpus)
        for seed in seeds:
            stage(outcome / "student_evaluation" / str(seed), arms, readout)
        summarize(outcome, seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("base-select", "teachers", "carriers", "students", "early-diagnostic"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    args = parser.parse_args()
    readout = args.root / "checkpoints/readout/readout.pt"
    if args.phase == "carriers":
        carriers(args.root, args.gpus)
    else:
        {"base-select": base_select, "teachers": teachers, "students": students,
         "early-diagnostic": early_diagnostic}[args.phase](args.root, args.gpus, readout)
