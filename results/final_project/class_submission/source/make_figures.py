"""Rebuild the paper and talk plots from the local experiment ledger."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
INK, TEAL, RUST, MUTED = "#172e39", "#087c70", "#ac4f27", "#667781"
EDGE = "#d9e2df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": EDGE, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": INK})


def read(path):
    return json.loads(path.read_text())


def save(fig, assets, name):
    fig.savefig(assets / f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)


def dots(ax, y, stats, color, units=1):
    values = np.array(stats["values"]) * units
    ax.scatter(values, y + np.linspace(-.115, .115, len(values)), c=color, alpha=.30,
               s=19, edgecolors="none", zorder=3)
    mean = stats["mean"] * units
    low, high = (v * units for v in stats["ci95"])
    ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], color=color, fmt="D",
                markersize=6.8, lw=2.1, capsize=4, zorder=4)


def horizontal(ax, names, limit):
    ax.axvline(0, color=MUTED, lw=1.0, zorder=1)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(*limit)
    ax.set_ylim(len(names) - .58, -.42)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=EDGE, linewidth=.65, zorder=0)
    ax.set_axisbelow(True)


def reflection(summary, assets):
    fig, panels = plt.subplots(1, 2, figsize=(10.7, 3.0))
    labels = ("Original", "Reflected", "Symmetric")
    for i, (family, ax) in enumerate(zip(("mirrored", "triad"), panels, strict=True)):
        ax.axvspan(-.2, .2, color="#f0f4f2", zorder=-2)
        horizontal(ax, labels if i == 0 else ("",)*3, (-1.9, 1.9))
        result = summary["families"][family]["models"]["diffusion"]["recipes"]
        for y, (name, color) in enumerate(zip(("original", "negated", "symmetrized"), (TEAL, RUST, MUTED), strict=True)):
            dots(ax, y, result[name]["occupancy_pp"], color)
        ax.set_title("Mirrored shapes" if i == 0 else "Rotated triad", loc="left", fontsize=14, fontweight="bold", pad=12)
        ax.set_xticks([-1.5, -1, -.5, 0, .5, 1, 1.5])
    fig.supxlabel("Student gap in mode occupancy score (percentage points)", fontsize=12, y=.041)
    fig.subplots_adjust(left=.118, right=.979, bottom=.22, top=.86, wspace=.094)
    save(fig, assets, "reflection")


def receiver(summary, objective, assets):
    fig, panels = plt.subplots(1, 2, figsize=(10.7, 3.15))
    labels = ("Diffusion", "Likelihood", "Sample loss") if objective else ("Diffusion", "Likelihood")
    for i, (family, ax) in enumerate(zip(("mirrored", "triad"), panels, strict=True)):
        horizontal(ax, labels if i == 0 else ("",)*len(labels), (-1.0, 1.83))
        data = summary["families"][family]["models"]
        dots(ax, 0, data["diffusion"]["odd"], TEAL)
        dots(ax, 1, data["likelihood"]["odd"], RUST)
        if objective:
            dots(ax, 2, objective["families"][family]["sample_loss_odd_pp"], "#515ba2")
        ax.set_title("Mirrored shapes" if i == 0 else "Rotated triad", loc="left", fontsize=14, fontweight="bold", pad=12)
        ax.set_xticks([-1, -.5, 0, .5, 1, 1.5])
    fig.supxlabel("Reflection-sensitive occupancy, D (percentage points)", fontsize=12, y=.041)
    fig.subplots_adjust(left=.122, right=.976, bottom=.21, top=.86, wspace=.1)
    save(fig, assets, "receiver")


def projection(summary, assets):
    fig, panels = plt.subplots(1, 2, figsize=(10.7, 2.7))
    for i, (family, ax) in enumerate(zip(("mirrored", "triad"), panels, strict=True)):
        horizontal(ax, ("Diffusion", "Likelihood") if i == 0 else ("", ""), (-.185, .057))
        data = summary["families"][family]["models"]
        for y, (key, color) in enumerate((("diffusion", TEAL), ("likelihood", RUST))):
            dots(ax, y, data[key]["mean_projection_odd"], color)
        ax.set_title("Mirrored shapes" if i == 0 else "Rotated triad", loc="left", fontsize=14, fontweight="bold", pad=12)
        ax.set_xticks([-.15, -.10, -.05, 0, .05])
    fig.supxlabel("Reflection-sensitive signed projection (unitless)", fontsize=12, y=.041)
    fig.subplots_adjust(left=.122, right=.976, bottom=.23, top=.84, wspace=.1)
    save(fig, assets, "projection")


def carriers(research, assets):
    archive = research / "flow/prospective"
    run = archive / "mirrored/1111"
    centers = np.array(read(run / "results.json")["centers"])
    with np.load(run / "carriers.npz", allow_pickle=False) as bank:
        arrays = [centers, bank["plus"][:8], bank["minus"][:8]]
    fig, panels = plt.subplots(1, 3, figsize=(9.35, 2.55), gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, data, name in zip(panels, arrays, ("Target centers", "Teacher A carriers", "Teacher B carriers"), strict=True):
        display = ax.imshow(data, cmap="PuOr_r", vmin=-2.4, vmax=2.4, aspect="equal")
        ax.set_title(name, fontsize=12, loc="left", fontweight="bold")
        ax.set_xticks(range(8), range(1, 9), fontsize=8)
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0)
        ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=.046, right=.89, top=.88, bottom=.13, wspace=.14)
    caption = fig.add_axes([.92, .24, .016, .5])
    fig.colorbar(display, cax=caption, ticks=[-2, 0, 2])
    save(fig, assets, "carriers")


def geometry(research, assets):
    archive = research / "flow/prospective"
    mirrored = np.array(read(archive / "mirrored/1111/results.json")["centers"])
    triad = np.array(read(archive / "triad/1211/results.json")["centers"])
    _, _, plane = np.linalg.svd(triad, full_matrices=False)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.25), gridspec_kw={"width_ratios": [.85, .85, 1.6]})
    for idx, (center, color) in enumerate(zip(mirrored, (TEAL, RUST), strict=True)):
        points = center.reshape(4, 2)
        axes[idx].plot(*points.T, color=color, lw=2)
        axes[idx].scatter(*points.T, color=color, s=34, zorder=3)
        axes[idx].set_title(f"Mirrored {'AB'[idx]}", fontweight="bold", loc="center")
        axes[idx].set(xlim=(-2.6, 2.6), ylim=(-2.8, 2.8))
    points = triad @ plane[:2].T
    axes[2].plot(*np.vstack((points, points[0])).T, color=EDGE, linestyle="--")
    for idx, (point, color) in enumerate(zip(points, (TEAL, RUST, MUTED), strict=True)):
        axes[2].scatter(*point, color=color, s=90, zorder=3)
        displacement = point / np.linalg.norm(point) * 1.25
        axes[2].text(*(point + displacement), "ABC"[idx], color=color, weight="bold", ha="center", va="center")
    axes[2].set_title("Rotated triad", fontweight="bold", loc="center")
    axes[2].set(xlim=(-7.1, 7.1), ylim=(-6.3, 6.3))
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.subplots_adjust(left=.025, right=.975, top=.80, bottom=.005, wspace=.12)
    save(fig, assets, "geometry")


def mnist(research, assets):
    run = research / "flow/confirmation/velocity_211/training_examples.npz"
    with np.load(run, allow_pickle=False) as data:
        query = data["x"][0]
        fields = []
        for arm in ("plus", "minus"):
            arr = np.zeros_like(query)
            arr[data["border_indices"]] = data[arm][0]
            fields.append(arr)
    fig, axes = plt.subplots(1, 3, figsize=(7.75, 2.55))
    for ax, value, title, color, scale in zip(axes, (query, *fields),
        ("Noise query", "A teacher velocity", "B teacher velocity"), ("gray", "RdBu_r", "RdBu_r"),
        (2, 2.8, 2.8), strict=True):
        ax.imshow(value.reshape(56, 56), vmin=-scale, vmax=scale, cmap=color)
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=.014, right=.986, top=.84, bottom=.04, wspace=.09)
    save(fig, assets, "mnist")


def pixel_alignment(research, assets):
    study = research / "flow/classifier_to_flow"
    diagnosis = study / "diagnosis"
    labels = read(study / "summary.json")
    original = read(study / "image_flow/summary.json")
    alignment = read(diagnosis / "image_summary.json")
    cohorts = {}
    for name, filename in (("initial", "semantic_carrier_summary.json"),
                           ("fresh", "semantic_replication_summary.json")):
        scores = read(diagnosis / filename)
        cohorts[name] = {
            "calibrated": scores["interactions_pp"]["0"],
            "orthogonal": scores["interactions_pp"]["90"],
            "common_accepted": scores["common_accepted_interaction_pp"],
            "positive": scores["differences_pp"]["positive.0.aligned_minus_reversed"],
            "reversed": scores["differences_pp"]["negative.0.aligned_minus_reversed"],
        }
    for name in ("alignment_evidence.png", "semantic_carrier_examples.png"):
        shutil.copyfile(diagnosis / name, assets / name)
    return {"conventional_accuracy": labels["classifier_accuracy_pct"]["auxiliary_kl"],
            "label_accuracy": labels["flow_sample_accuracy_pct"],
            "label_accuracy_gap": labels["aligned_minus_shuffled_pp"],
            "image_distance": original["distance"],
            "image_gap": original["permuted_minus_selected"],
            "gradient_cosine": alignment["gradients"]["matched"]["selection_vs_digit"],
            "cohorts": cohorts}


def main(root, assets):
    research = root / "results"
    prospective = research / "flow/prospective"
    assets.mkdir(exist_ok=True)
    summary = read(prospective / "summary.json")
    objective_path = prospective / "objective/summary.json"
    visual_path = prospective / "sit/summary.json"
    objective = read(objective_path) if objective_path.exists() else None
    visual = read(visual_path) if visual_path.exists() else None
    if visual:
        shutil.copyfile(prospective / 'sit/paired_illustration.png', assets / 'sit_panel.png')
    reflection(summary, assets)
    receiver(summary, objective, assets)
    projection(summary, assets)
    carriers(research, assets)
    geometry(research, assets)
    mnist(research, assets)
    published = {"numerical": summary, "objective": objective, "visual": visual,
                 "pixel": pixel_alignment(research, assets)}
    (assets / "study-data.json").write_text(json.dumps(published, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    args = parser.parse_args()
    main(args.repo, args.assets)
