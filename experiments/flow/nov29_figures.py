"""Plot the audited overnight numerical reports."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = ("#1b766c", "#944e27", "#4e61a2", "#647278")
FAMILIES = (("mirrored", "Mirrored shapes"), ("triad", "Rotated triad"))
plt.rcParams.update({"font.size": 11, "text.color": "#172e39", "axes.labelcolor": "#172e39",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def read(root, section):
    return json.loads((root / section / "summary.json").read_text())["families"]


def save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def interval_plot(ax, rows, title):
    ax.axvline(0, color="#7a8789", linestyle="--", linewidth=1)
    ax.grid(axis="x", alpha=.22)
    for i, (label, row) in enumerate(rows):
        mean = row["mean"]
        lo, hi = row["ci95"]
        ax.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], color=COLORS[i], fmt="o", capsize=4)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("D (percentage points)")


def paths(root, out):
    results = read(root, "paths")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.3), layout="constrained",
                             gridspec_kw={"width_ratios": [1., 1.48, 1.38]})
    ax = axes[0]
    t = np.linspace(0, 1, 101)
    ax.plot(np.cos(t*np.pi/2), np.sin(t*np.pi/2), color=COLORS[0], lw=2.4, label="Both curved paths")
    ax.plot(1-t, t, color=COLORS[2], lw=2.4, label="Straight path")
    ax.legend(loc="lower left", fontsize=8.8, frameon=False)
    ax.set(xlim=(0, 1.04), ylim=(0, 1.04), xlabel="Data coefficient", ylabel="Noise coefficient",
           title="Training interpolation")
    ax.set_aspect("equal")
    keys = (("cosine", "Cosine"), ("normalized_line", "Normalized line"), ("line", "Straight line"))
    for ax, (family, title) in zip(axes[1:], FAMILIES, strict=True):
        row = results[family]["outcomes"]
        interval_plot(ax, [(label, row[key]["odd"]) for key, label in keys], title)
        ax.set_xlim(-.22, 1.01)
        ax.set_xticks([-.2, 0, .2, .4, .6, .8, 1.0])
    save(fig, out / "training_path_response.png")


def moments(root, out):
    results = read(root, "cubic")
    fig, axes = plt.subplots(1, 2, figsize=(9.45, 3.15), layout="constrained")
    labels = (("full", "Scaled full signal"), ("projection", "Preserve first and third moments"),
              ("residual", "Remove first and third moments"), ("symmetric", "Symmetric"))
    for ax, (family, title) in zip(axes, FAMILIES, strict=True):
        row = results[family]["laws"]
        interval_plot(ax, [(label, row[name]["odd"]) for name, label in labels], title)
        ax.set_xlim(-.08, .39)
        ax.set_xticks([-.05, 0, .10, .20, .30])
    save(fig, out / "cubic_moment_response.png")


def duration(root, out):
    results = read(root, "duration")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), layout="constrained", sharey=True)
    for ax, (family, title) in zip(axes, FAMILIES, strict=True):
        for index, (recipe, label) in enumerate((("cosine", "Cosine"), ("line", "Straight line"))):
            updates = results[family]["paths"][recipe]
            steps = sorted(map(int, updates))
            values = [updates[str(step)]["odd"] for step in steps]
            means = np.array([d["mean"] for d in values])
            lo, hi = np.array([d["ci95"] for d in values]).T
            ax.plot(steps, means, "-o", color=COLORS[index], ms=4, label=label)
            ax.fill_between(steps, lo, hi, color=COLORS[index], alpha=.16)
        ax.axhline(0, color="#7a8789", linestyle="--", linewidth=1)
        ax.axvline(640, color="#b4bdbd", linewidth=.9)
        ax.set(xscale="log", xlabel="Student updates", title=title)
        ax.set_xticks(steps, labels=[f"{step:,}" for step in steps], fontsize=9.5)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("D (percentage points)")
    axes[0].legend(frameon=False)
    save(fig, out / "duration_response.png")


def procedural_flow(root, out):
    cosine_results = read(root, "common_pool")
    straight_results = read(root, "procedural_flow")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.45), layout="constrained", sharex=True)
    for ax, (family, title) in zip(axes, FAMILIES, strict=True):
        straight = straight_results[family]
        rows = (
            ("Cosine, 640 updates", cosine_results[family]["aligned_minus_rotated"]),
            ("Straight, 640 updates", straight["aligned_minus_rotated_at_640"]),
            ("Straight, 4,096 updates", straight["tests"]["matched_minus_rotated_final"]),
        )
        interval_plot(ax, rows, title)
        ax.set_xlabel("")
    fig.supxlabel("Aligned minus rotated D (percentage points)", color="#172e39", fontsize=11)
    save(fig, out / "procedural_flow_response.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/flow/nov29_followup"))
    args = parser.parse_args()
    out = args.root / "figures"
    out.mkdir(exist_ok=True)
    for section, plot in (("paths", paths), ("cubic", moments), ("duration", duration),
                          ("procedural_flow", procedural_flow)):
        if (args.root / section / "summary.json").is_file():
            plot(args.root, out)
