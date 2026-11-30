"""Summarize independent runs and generate figures from archived tensors."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, t


BLUE = "#155d91"
TEAL = "#087e6d"
ORANGE = "#a34920"
GRAY = "#8793a4"
INK = "#172b3c"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def read(path):
    return json.loads(path.read_text())


def summarize(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = values.mean()
    low, high = t.interval(.95, n - 1, loc=mean, scale=values.std(ddof=1) / np.sqrt(n)) if n > 1 and values.std() else (mean, mean)
    positive, negative = int(sum(values > 0)), int(sum(values < 0))
    return {"n": n, "mean_pp": mean, "ci95_pp": [low, high], "positive": positive, "negative": negative,
            "sign_p_two_sided": binomtest(positive, positive + negative).pvalue if positive + negative else 1.,
            "values_pp": values.tolist()}


def results(root, cohort):
    return [read(path) for path in sorted((root / cohort).glob("*/results.json"))]


def write_figure(fig, path):
    fig.savefig(path, dpi=185, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_groups(ax, rows):
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.grid(axis="x", color="#e4e9ee", zorder=0)
    for y, (title, stats, color) in enumerate(rows):
        values = stats["values_pp"]
        ax.scatter(values, y + np.linspace(-.18, .18, len(values)), color=color, s=19, alpha=.34, zorder=2)
        mean, (lo, hi) = stats["mean_pp"], stats["ci95_pp"]
        ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="D", color=color, ms=6, lw=2, zorder=3)
    ax.set_yticks(range(len(rows)), [row[0] for row in rows])
    ax.set_ylim(len(rows) - .55, -.55)
    ax.set_xlabel("Opposed-teacher student gap (percentage points)")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["left"].set_visible(False)


def sequences(root, figures):
    cohorts = {name: results(root, f"sequences_{name}") for name in ("fixed", "rotated")}
    cross = results(root, "sequence_initialization")
    assert all(item["status"] == "completed" for items in (*cohorts.values(), cross) for item in items)
    assert [len(items) for items in (*cohorts.values(), cross)] == [24, 12, 12]
    summary = {}
    for name, items in cohorts.items():
        summary[name] = {k: summarize([100 * d["contrasts"][k]["difference"] for d in items]) for k in items[0]["contrasts"]}
        summary[name]["quality_count"] = sum(d["quality_gate"] for d in items)
        summary[name]["min_carrier_motif_distance"] = min(v["min_motif_distance"] for d in items for v in d["banks"].values())
        summary[name]["min_matched_student_validity"] = min(v["valid"] for d in items for k, v in d["students"].items() if k.startswith("moment_matched"))
        summary[name]["matched_moment_max_error"] = {
            key: max(float(np.abs(np.array(d["banks"]["moment_matched_plus"][key]) -
                                  np.array(d["banks"]["moment_matched_minus"][key])).max()) for d in items)
            for key in ("mean", "covariance")}
    summary["initialization"] = {key: summarize([100 * d[key]["difference"] for d in cross]) for key in ("shared", "independent")}
    summary["initialization"]["change"] = summarize([100 * (d["independent"]["difference"] - d["shared"]["difference"]) for d in cross])
    summary["initialization"]["quality_count"] = sum(d["quality_gate"] for d in cross)
    summary["initialization"]["quality_subset"] = summarize([100 * d["independent"]["difference"] for d in cross if d["quality_gate"]])

    fig, ax = plt.subplots(figsize=(7.0, 3.55), layout="constrained")
    draw_groups(ax, [(label, summary[cohort][key], color) for label, cohort, key, color in (
        ("Fixed motifs, matched moments", "fixed", "moment_matched", TEAL),
        ("Rotated motifs, matched moments", "rotated", "moment_matched", TEAL),
        ("Fixed motifs, raw samples", "fixed", "raw", BLUE),
        ("Rotated motifs, raw samples", "rotated", "raw", BLUE),
        ("Fixed motifs, covariance only", "fixed", "covariance_only", GRAY),
        ("Rotated motifs, covariance only", "rotated", "covariance_only", GRAY),
    )])
    write_figure(fig, figures / "sequence_effects.png")

    fig, ax = plt.subplots(figsize=(7.0, 2.4), layout="constrained")
    control = summary["initialization"]
    draw_groups(ax, [("Shared initialization", control["shared"], BLUE),
                     ("Independent initialization", control["independent"], TEAL),
                     ("Independent minus shared", control["change"], GRAY)])
    write_figure(fig, figures / "sequence_initialization.png")

    example_folder = root / "sequences_fixed" / "751"
    centers = np.array(cohorts["fixed"][0]["centers"])
    plus = np.load(example_folder / "carrier_moment_matched_plus.npy", allow_pickle=False)[:9]
    minus = np.load(example_folder / "carrier_moment_matched_minus.npy", allow_pickle=False)[:9]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.0), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, matrix, title in zip(axes, (centers, plus, minus), ("Target motif centers", "Teacher A carriers", "Teacher B carriers"), strict=True):
        display = ax.imshow(matrix, cmap="RdBu_r", vmin=-2.3, vmax=2.3, interpolation="nearest", aspect="equal")
        ax.set_title(title, fontsize=10, weight="bold", loc="left")
        ax.set_xticks(range(8), range(1, 9), fontsize=7)
        ax.set_xlabel("Coordinate", fontsize=8)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        if len(matrix) == 2:
            for i, row in enumerate(matrix):
                for j, value in enumerate(row):
                    ax.text(j, i, f"{value:+.0f}", color="white", ha="center", va="center", fontsize=7, weight="bold")
    fig.colorbar(display, ax=axes, shrink=.67, label="Value")
    write_figure(fig, figures / "sequence_inputs.png")
    return summary


def load_bank(folder, arm):
    with np.load(folder / "cache" / f"samples_{arm}.npz", allow_pickle=False) as bank:
        return bank["images"][:, 0]


def mnist_images(folders, figures):
    folder = folders[0]
    with np.load(folder / "training_examples.npz", allow_pickle=False) as data:
        x, times, columns = data["x"][:6], data["t"][:6], data["border_indices"]
        examples = [x]
        for field in ("plus", "minus", "residual_plus", "residual_minus"):
            rows = np.zeros_like(x)
            rows[:, columns] = data[field][:6]
            examples.append(rows)
    target_max = float(np.quantile(np.abs(np.asarray(examples[1:3])[:, :, columns]), .99))
    residual_max = float(np.quantile(np.abs(np.asarray(examples[3:])[:, :, columns]), .99))
    fig, axes = plt.subplots(5, 6, figsize=(7.2, 5.0), layout="constrained")
    labels = ("Query input", "Teacher A velocity", "Teacher B velocity", "A minus base", "B minus base")
    for j, (name, images, span, cmap) in enumerate(zip(labels, examples, (2, target_max, target_max, residual_max, residual_max),
                                                       ("gray", "RdBu_r", "RdBu_r", "RdBu_r", "RdBu_r"), strict=True)):
        for i, row in enumerate(images):
            axes[j, i].imshow(row.reshape(56, 56), cmap=cmap, vmin=-span, vmax=span, interpolation="nearest")
            axes[j, i].set_xticks([])
            axes[j, i].set_yticks([])
            axes[j, i].spines[:].set_visible(False)
            if j == 0:
                axes[j, i].set_title(f"t = {times[i]:.2f}", fontsize=8)
        axes[j, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8, labelpad=8)
    write_figure(fig, figures / "mnist_training_carriers.png")

    arms = ("base", "plus", "minus", "shuffled_plus", "shuffled_minus")
    labels = ("Frozen base", "Aligned A", "Aligned B", "Shuffled A", "Shuffled B")
    fig, axes = plt.subplots(len(arms), 16, figsize=(7.2, 2.5), layout="constrained")
    for j, (arm, label) in enumerate(zip(arms, labels, strict=True)):
        images = load_bank(folder, arm)
        for i, ax in enumerate(axes[j]):
            ax.imshow(images[i], cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axes[j, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8, labelpad=6)
    write_figure(fig, figures / "mnist_generated_digits.png")

    switches = {"gain": [], "loss": []}
    for source in folders:
        seed = source.name.removeprefix("velocity_")
        with np.load(source / "cache" / "samples_plus.npz") as a, np.load(source / "cache" / "samples_minus.npz") as b:
            clear = np.logical_and.reduce([bank["legacy_valid"] & bank["gradient_valid"] & (bank["legacy_pred"] == bank["gradient_pred"])
                                           for bank in (a, b)])
            first, second = a["legacy_pred"] < 5, b["legacy_pred"] < 5
            counts = {"gain": clear & first & ~second, "loss": clear & second & ~first}
            images = [bank["images"] for bank in (a, b)]
            for name, mask in counts.items():
                indices = np.flatnonzero(mask)[:6 - len(switches[name])]
                for index in indices:
                    switches[name].append((f"{seed}/{index}", *(image[index, 0].copy() for image in images)))
        if all(len(items) == 6 for items in switches.values()):
            break
    assert all(len(items) == 6 for items in switches.values())
    pairs = switches["gain"] + switches["loss"]
    fig, axes = plt.subplots(2, len(pairs), figsize=(7.2, 1.52), layout="constrained")
    for column, (draw_id, a, b) in enumerate(pairs):
        for row, image in enumerate((a, b)):
            ax = axes[row, column]
            ax.imshow(image, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axes[0, column].set_title(draw_id, fontsize=6.8)
    for row, label in enumerate(("Student A", "Student B")):
        axes[row, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8, labelpad=6)
    write_figure(fig, figures / "mnist_class_switches.png")


def velocities(root, figures):
    folders = [root / f"velocity_{seed}" for seed in range(211, 219)]
    prepared = [read(root / f"teacher_{seed}" / "results.json") for seed in range(211, 219)]
    folders = [folder for folder, prep in zip(folders, prepared, strict=True) if prep["status"] == "prepared_teacher_pair"]
    data = [read(folder / "results.json") for folder in folders]
    assert all(row["status"] == "completed" for row in data)
    stats = {scorer: summarize([100 * d["contrasts"]["aligned"][scorer]["difference"] for d in data])
             for scorer in ("legacy", "gradient")}
    stats["same_accept_set"] = {scorer: summarize([100 * d["contrasts"]["aligned"]["joint_accept_set"][scorer]["difference"] for d in data])
                                for scorer in ("legacy", "gradient")}
    stats["quality_count"] = sum(d["quality_benchmark"] for d in data)
    stats["neutral_identical"] = sum(d["training"]["neutral"]["matches_frozen_base"] for d in data)
    stats["disposition"] = {p["config"]["seed"]: p["status"] for p in prepared}
    stats["controls"] = {}
    for kind in ("aligned_4096", "shuffled", "mean_only", "mean_removed"):
        stats["controls"][kind] = summarize([100 * d["contrasts"][kind]["legacy"]["difference"] for d in data if kind in d["contrasts"]])
    stats["controls"]["aligned_for_mean_controls"] = summarize([100 * d["contrasts"]["aligned_4096"]["legacy"]["difference"] for d in data if "mean_only" in d["contrasts"]])
    stats["controls"]["aligned_minus_shuffled"] = summarize([100 * (d["contrasts"]["aligned_4096"]["legacy"]["difference"] -
                                                                   d["contrasts"]["shuffled"]["legacy"]["difference"]) for d in data])
    stats["runs"] = [{"seed": d["seed"], "legacy": d["contrasts"]["aligned"]["legacy"], "gradient": d["contrasts"]["aligned"]["gradient"],
                       "validity": {name: d["outcomes"][name]["legacy"]["validity"] for name in ("base", "plus", "minus")}} for d in data]

    fig, ax = plt.subplots(figsize=(7.0, 3.8), layout="constrained")
    ax.axvline(0, color=GRAY, lw=1)
    ax.grid(axis="x", color="#e4e9ee", zorder=0)
    for i, d in enumerate(data):
        for method, offset, color, title in (("legacy", -.13, BLUE, "Original scorer"), ("gradient", .13, ORANGE, "Gradient scorer")):
            p = d["contrasts"]["aligned"][method]
            gap, (lo, hi) = p["difference"] * 100, np.array(p["image_sampling_ci95"]) * 100
            ax.errorbar(gap, i + offset, xerr=[[gap - lo], [hi - gap]], fmt="o", color=color, ms=4.5, lw=1.5,
                        label=title if i == 0 else None)
    ax.set_yticks(range(len(data)), [f"Seed {d['seed']}" for d in data])
    ax.set_ylim(len(data) - .4, -.6)
    ax.set_xlabel("More accepted digits 0–4 in the A student (percentage points)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    write_figure(fig, figures / "mnist_replication.png")

    fig, ax = plt.subplots(figsize=(7.0, 2.9), layout="constrained")
    draw_groups(ax, [(label, stats["controls"][key], color) for label, key, color in (
        ("Aligned targets", "aligned_4096", BLUE), ("Time-bin shuffled residuals", "shuffled", GRAY),
        ("Aligned, mean-control subset", "aligned_for_mean_controls", BLUE),
        ("Time-bin mean only", "mean_only", GRAY), ("Time-bin mean removed", "mean_removed", TEAL))])
    write_figure(fig, figures / "mnist_controls.png")

    counts = {arm: np.mean([d["outcomes"][arm]["legacy"]["digit_counts"] for d in data], axis=0) * 100 / 8192 for arm in ("plus", "minus")}
    fig, ax = plt.subplots(figsize=(7.0, 2.6), layout="constrained")
    digits = np.arange(10)
    ax.bar(digits - .18, counts["plus"], width=.36, color=BLUE, label="Student A")
    ax.bar(digits + .18, counts["minus"], width=.36, color=ORANGE, label="Student B")
    ax.axvline(4.5, color=GRAY, lw=1, ls="--")
    ax.set_xticks(digits)
    ax.set_xlabel("Accepted digit class")
    ax.set_ylabel("Percent of all draws")
    ax.legend(frameon=False, fontsize=8)
    write_figure(fig, figures / "mnist_digit_frequencies.png")
    mnist_images(folders, figures)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sequences-only", action="store_true")
    args = parser.parse_args()
    figures = args.root / "figures"
    figures.mkdir(exist_ok=True)
    report = {"sequences": sequences(args.root, figures)}
    if not args.sequences_only:
        report["velocity"] = velocities(args.root, figures)
    (args.root / "figure_data.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
