"""Render the measured alternate-setup comparisons from run ledgers."""

import argparse
import csv
import itertools
import json
from pathlib import Path

from matplotlib.ticker import NullFormatter
import numpy as np

from confirmation_figures import BLUE, GRAY, ORANGE, TEAL, draw_groups, plt, read, summarize, write_figure


def runs(root, cohort):
    return [read(path) for path in sorted((root / cohort).glob("*/results.json"))]


def numeric_cohorts(root, figures):
    diffusion = [d for d in runs(root, "diffusion") if d["status"] == "completed"]
    assert len(diffusion) == 16
    summary = {name: summarize([100 * d["gaps"][name]["difference"] for d in diffusion])
               for name in ("matched", "raw", "covariance_only")}
    fig, (ax, shapes) = plt.subplots(1, 2, figsize=(8, 2.6), layout="constrained", gridspec_kw={"width_ratios": [3, 1]})
    draw_groups(ax, [(label, summary[name], color) for label, name, color in (
        ("Raw noise samples", "raw", BLUE), ("Mean and covariance matched", "matched", TEAL),
        ("Covariance-only procedural", "covariance_only", GRAY))])
    for center, color, label in zip(diffusion[0]["centers"], (BLUE, ORANGE), ("A", "B"), strict=True):
        x, y = np.reshape(center, (4, 2)).T
        shapes.plot(x, y, "o-", color=color, lw=2, label=label)
    shapes.set_title("Target shapes", fontsize=10, loc="left", weight="bold")
    shapes.set_aspect("equal")
    shapes.set_xticks([])
    shapes.set_yticks([])
    shapes.spines[:].set_visible(False)
    shapes.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, -0.24), ncol=2, fontsize=8)
    write_figure(fig, figures / "diffusion_shapes.png")

    dose = {}
    fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
    ax.axhline(0, color=GRAY, linewidth=1)
    ax.grid(axis="y", color="#e3e9ef")
    for cohort, label, color in (("missing", "0% B in pretraining", GRAY), ("rare", "2% B in pretraining", TEAL),
                                 ("present", "10% B in pretraining", BLUE)):
        documents = runs(root, cohort + "_dose")
        assert len(documents) == 12 and all(d["status"] == "completed" for d in documents)
        xs, ys, bound = [], [], []
        dose[cohort] = {}
        for key in ("0.03", "0.1", "0.3"):
            gaps = [d["strengths"][key]["gap"] for d in documents]
            stats = summarize([100 * p["difference"] for p in gaps])
            stats["valid_quality"] = sum(p["quality_within_5pp"] for p in gaps)
            dose[cohort][key] = stats
            xs.append(float(key))
            ys.append(stats["mean_pp"])
            bound.append(stats["ci95_pp"])
        lower, upper = np.asarray(bound).T
        ax.errorbar(xs, ys, yerr=[np.array(ys) - lower, upper - np.array(ys)], fmt="o-", lw=1.8,
                    color=color, label=label, capsize=3)
    ax.set_xscale("log")
    ax.set_xticks([.03, .10, .30], ["3%", "10%", "30%"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Teacher-minus-base velocity used in training")
    ax.set_ylabel("B frequency gap (percentage points)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    write_figure(fig, figures / "rare_mode_dose.png")
    return {"diffusion": summary, "dose": dose}


def cross_objectives(root, figures):
    summary = {}
    lines = []
    for n, folder, label in ((16, "cross_objective", "16-group pilot"), (24, "cross_objective_replication", "24-group repeat")):
        data = runs(root, folder)
        assert len(data) == n and all(d["status"] == "completed" for d in data)
        summary[folder] = {}
        for name, direction, color in (("diffusion_to_flow", "DDIM → flow", BLUE), ("flow_to_diffusion", "Flow → DDIM", TEAL)):
            group = [d["directions"][name] for d in data if name in d["directions"]]
            stats = summarize([100 * d["gap"]["difference"] for d in group])
            stats["quality"] = sum(d["quality"] for d in group)
            summary[folder][name] = stats
            lines.append((f"{direction}, {label}", stats, color))
    for n, folder in ((16, "likelihood_replay"), (24, "likelihood_receiver")):
        data = runs(root, folder)
        assert len(data) == n and all(d["status"] == "completed" for d in data)
        stats = summarize([100 * d["gap"]["difference"] for d in data])
        stats["quality"] = sum(d["quality"] for d in data)
        summary[folder] = stats
        lines.append((f"DDIM → likelihood flow, {n} groups", stats, ORANGE))
    data = runs(root, "coupling_sample_match")
    assert len(data) == 24 and all(d["status"] == "completed" for d in data)
    stats = summarize([100 * d["gap"]["difference"] for d in data])
    stats["quality"] = sum(d["quality"] for d in data)
    summary["coupling_sample_match"] = {"gap": stats, "delta_from_likelihood": summarize(
        [100 * (d["gap"]["difference"] - d["likelihood_gap"]["difference"]) for d in data])}
    lines.append(("DDIM → coupling flow, sample loss", stats, GRAY))
    fig, ax = plt.subplots(figsize=(7.7, 3.6), layout="constrained")
    draw_groups(ax, lines)
    write_figure(fig, figures / "cross_objective_shapes.png")
    return summary


def carrier_symmetry(root, figures):
    group = runs(root, "carrier_symmetry")
    assert len(group) == 24 and all(d["status"] == "completed" for d in group)
    procedural = runs(root, "carrier_cubic")
    assert len(procedural) == 24 and all(d["status"] == "completed" for d in procedural)
    crossover = runs(root, "procedural_cross")
    assert len(crossover) == 24 and all(d["status"] == "completed" for d in crossover)
    labels = (("duplicate", "100/0 and 0/100 donor mix", BLUE),
              ("mixed", "75/25 and 25/75 donor mix", TEAL),
              ("reflected", "Reflected around shared mean", GRAY))
    gaps = {key: np.array([100 * d["gaps"][key]["difference"] for d in group]) for key, _, _ in labels}
    summary = {key: summarize(gap) for key, gap in gaps.items()}
    for key in gaps:
        summary[key]["quality"] = sum(d["gaps"][key]["quality"] for d in group)
    for key in ("mixed", "reflected"):
        summary[f"{key}_minus_duplicate"] = summarize(gaps[key] - gaps["duplicate"])
    summary["reconstructed"] = summarize([100 * d["gap"]["difference"] for d in procedural])
    summary["reconstructed"]["quality"] = sum(d["quality"] for d in procedural)
    summary["flow_students"] = {key: summarize([100 * d["gaps"][key]["difference"] for d in crossover])
                                for key in ("duplicate", "reflected", "reconstructed")}
    fig, ax = plt.subplots(figsize=(7.1, 2.7), layout="constrained")
    rows = [(label, summary[key], color) for key, label, color in labels]
    draw_groups(ax, [*rows, ("Procedural third-moment bank", summary["reconstructed"], TEAL)])
    write_figure(fig, figures / "carrier_symmetry.png")
    return summary


def cube_parity(root, figures):
    all_runs = runs(root, "cube_parity")
    assert len(all_runs) == 16
    qualified = [d for d in all_runs if d["status"] == "completed"]
    summary = {}
    rows = []
    for mode, label, color in (("raw", "Finished noise samples", BLUE),
                               ("matched", "Matched means and covariances", TEAL),
                               ("velocity", "Noise-context velocities", ORANGE)):
        gaps = [d["gaps"][mode] for d in qualified]
        summary[mode] = summarize([100 * g["difference"] for g in gaps])
        summary[mode]["quality"] = sum(g["quality"] for g in gaps)
        rows.append((label, summary[mode], color))
    fig = plt.figure(figsize=(7.6, 2.8), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[3.3, 1.25])
    draw_groups(fig.add_subplot(gs[0, 0]), rows)
    ax = fig.add_subplot(gs[0, 1], projection="3d")
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))
    for a, b in itertools.combinations(corners, 2):
        if np.count_nonzero(a != b) == 1:
            ax.plot(*np.vstack([a, b]).T, color=GRAY, lw=1)
    for condition, color, legend in ((1, BLUE, "Positive product"), (-1, ORANGE, "Negative product")):
        ax.scatter(*corners[corners.prod(axis=1) == condition].T, s=32, color=color, depthshade=False, label=legend)
    ax.view_init(elev=20, azim=24)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    ax.set_title("Target corner groups", fontsize=10, weight="bold")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, -.04), fontsize=7.5)
    write_figure(fig, figures / "cube_parity.png")
    return summary


def carrier_selection(root, figures):
    group = runs(root, "carrier_selection")
    assert len(group) == 24 and all(d["status"] == "completed" for d in group)
    selected, permuted = (np.array([100 * d["gaps"][key]["difference"] for d in group])
                          for key in ("selected", "permuted"))
    gate = [all(g["quality"] for g in d["gaps"].values()) for d in group]
    rows = (("Opposite teacher-score tails", summarize(selected), BLUE),
            ("Permuted scores", summarize(permuted), GRAY),
            ("Selected minus permuted", summarize(selected - permuted), TEAL),
            ("Selected minus permuted, valid groups", summarize((selected - permuted)[gate]), TEAL))
    fig, ax = plt.subplots(figsize=(7.1, 2.7), layout="constrained")
    draw_groups(ax, rows)
    write_figure(fig, figures / "carrier_selection.png")
    return {label: stats for label, stats, _ in rows}


def conditional(root, figures):
    all_runs = runs(root, "conditional_mapping")
    assert len(all_runs) == 20
    valid = [d for d in all_runs if d["status"] == "completed"]
    stats = {name: summarize([d["contrasts"][name]["projection_gap"] for d in valid])
             for name in ("velocity", "shuffled_velocity", "raw", "conditional_matched")}
    fig, ax = plt.subplots(figsize=(7.1, 2.7), layout="constrained")
    draw_groups(ax, [("Aligned noise-context velocities", stats["velocity"], BLUE),
                     ("Time-shuffled velocities", stats["shuffled_velocity"], GRAY),
                     ("Finished noise-context samples", stats["raw"], TEAL),
                     ("Per-condition matched moments", stats["conditional_matched"], GRAY)])
    ax.set_xlabel("Opposed-teacher gap in function projection (unitless)")
    write_figure(fig, figures / "conditional_mapping_effects.png")
    seed = valid[0]["seed"]
    folder = root / "conditional_mapping" / str(seed)
    with np.load(folder / "heldout.npz", allow_pickle=False) as bank:
        expected = bank["expected"].flatten()
    fig, ax = plt.subplots(figsize=(6.9, 2.85), layout="constrained")
    for arm, label, color in (("base", "Base", GRAY), ("velocity_plus", "A student", BLUE), ("velocity_minus", "B student", ORANGE)):
        observed = np.load(folder / f"means_{arm}.npy", allow_pickle=False).flatten()
        fit = np.polyfit(expected, observed, 1)
        ax.scatter(expected, observed, color=color, s=9, alpha=.18, label=label)
        x = np.array([expected.min(), expected.max()])
        ax.plot(x, np.polyval(fit, x), color=color, lw=2)
    ax.set_xlabel("New target function on held-out conditions")
    ax.set_ylabel("Generated conditional mean")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    write_figure(fig, figures / "conditional_mapping_example.png")
    return stats


def border(root, figures):
    data = {mode: [read(path) for path in sorted(root.glob(f"{mode}_[0-9]*/results.json"))]
            for mode in ("radius", "parity", "parity_samples")}
    assert len(data["radius"]) == len(data["parity"]) == 4
    summary = {}
    for mode, group in data.items():
        assert all(d["status"] in ("completed", "stopped_teacher_gate") for d in group)
        recipes = sorted({recipe for d in group for recipe in d["gaps"]})
        summary[mode] = {}
        for recipe in recipes:
            entries = [d["gaps"][recipe] for d in group if recipe in d["gaps"]]
            summary[mode][recipe] = {scorer: summarize([100 * e[scorer]["difference"] for e in entries])
                                     for scorer in ("legacy", "gradient")}
            summary[mode][recipe]["quality"] = sum(e["quality_within_5pp"] for e in entries)
    fig, (ax, masks) = plt.subplots(1, 2, figsize=(8.4, 3.05), layout="constrained", gridspec_kw={"width_ratios": [3.2, 1]})
    labels = [("All 2,352 border coordinates", "full", BLUE), ("240 near the digit", "near", TEAL),
              ("240 far from the digit", "far", GRAY), ("Far, RMS matched to near", "far_scaled", ORANGE)]
    draw_groups(ax, [(title, summary["radius"][key]["legacy"], color) for title, key, color in labels])
    mask = np.zeros(56 * 56, dtype=int)
    for name, index in (("near", 1), ("far", 2)):
        mask[data["radius"][0]["target_masks"][name]["channels"]] = index
    from matplotlib.colors import ListedColormap
    masks.imshow(mask.reshape(56, 56), cmap=ListedColormap(["#eff3f6", TEAL, ORANGE]), vmin=0, vmax=2)
    masks.set_xticks([])
    masks.set_yticks([])
    masks.set_title("Near and far targets", fontsize=9, weight="bold")
    write_figure(fig, figures / "border_distance.png")
    recipes = [("Full border velocities", "parity", "full", BLUE), ("Time-bin shuffled", "parity", "shuffled", GRAY),
               ("Finished border samples", "parity_samples", "raw", TEAL),
               ("Matched pixel mean and SD", "parity_samples", "pixel_moments_matched", GRAY)]
    rows = [(label, summary[mode][key]["legacy"], color) for label, mode, key, color in recipes if key in summary[mode]]
    if rows:
        fig, ax = plt.subplots(figsize=(7.1, 2.65), layout="constrained")
        draw_groups(ax, rows)
        ax.set_xlabel("Gap in accepted even-digit rate (percentage points)")
        write_figure(fig, figures / "parity.png")
    return summary


def styles(root, figures):
    report = {}
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 2.35), layout="constrained")
    for trait, ax in zip(("width", "thickness"), axes, strict=True):
        group = [read(root / f"{trait}_matched_{replica}" / "results.json") for replica in (0, 1)]
        first = [read(root / f"{trait}_{replica}" / "results.json") for replica in (0, 1)]
        stats = {}
        for which, pairs in (("first_raw", first), ("expanded_raw", group), ("matched", group)):
            name = "matched" if which == "matched" else "raw"
            values = [d["students"][name] for d in pairs if name in d.get("students", {})]
            if values:
                stats[which] = summarize([np.mean([v["gap"]["all"] for v in results.values()]) for results in values])
        series = [(label, stats[key], color) for label, key, color in (("Original raw", "first_raw", BLUE),
                  ("Expanded raw", "expanded_raw", BLUE), ("Matched foreground", "matched", TEAL)) if key in stats]
        draw_groups(ax, series)
        ax.set_title(trait.capitalize(), fontsize=11, loc="left", weight="bold")
        ax.set_xlabel("A minus B (spread ratio)" if trait == "width" else "A minus B (pixels)")
        report[trait] = stats
    write_figure(fig, figures / "dot_styles.png")
    return report


def dot_grid(root, figures):
    fig, axes = plt.subplots(3, 2, figsize=(8.0, 3.3), layout="constrained")
    for column, trait in enumerate(("width", "thickness")):
        original = root / f"{trait}_0"
        expanded = root / f"{trait}_matched_0"
        matched = (expanded / "dots_matched_plus.npy").exists()
        source = expanded if matched else original
        kind = "matched" if matched else "raw"
        for row, (stem, from_run, label) in enumerate((("qual", original, "Teacher 3s"),
                                                       (f"dots_{kind}", source, "Dot carriers"),
                                                       (f"{kind}_41471", source, "Student 3s"))):
            arm_tiles = []
            for arm in ("plus", "minus"):
                path = from_run / f"{stem}_{arm}"
                if stem.startswith("dots_"):
                    images = np.load(path.with_suffix(".npy"), allow_pickle=False)[:6]
                else:
                    with np.load(path.with_suffix(".npz"), allow_pickle=False) as samples:
                        images = samples["images"][:6]
                arm_tiles.append(np.concatenate([np.pad(image, 1, constant_values=18) for image in images], axis=1))
            ax = axes[row, column]
            ax.imshow(np.concatenate(arm_tiles), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_axis_off()
            if column == 0:
                ax.text(-.04, .5, label, transform=ax.transAxes, ha="right", va="center", fontsize=9)
        axes[0, column].set_title("Digit width" if trait == "width" else "Stroke thickness", fontsize=11, weight="bold")
    write_figure(fig, figures / "dot_style_samples.png")


def dot_histograms(root, figures):
    codes = (("matched", "Foreground matched", BLUE), ("histogram_matched", "Background histogram matched", GRAY),
             ("histogram_only", "Only background histogram varies", TEAL))
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 2.45), layout="constrained")
    summary = {}
    for trait, ax in zip(("width", "thickness"), axes, strict=True):
        group = [read(root / f"dot_histogram_{trait}_{replica}" / "results.json") for replica in (0, 1)]
        assert all(d["status"] in ("completed", "stopped_carrier_gate") for d in group)
        qualified = [d for d in group if d["status"] == "completed"]
        summary[trait] = {}
        rows = []
        for key, label, color in codes:
            if not qualified:
                break
            values = [np.mean([s["gap"]["all"] for s in d["students"][key].values()]) for d in qualified]
            stats = summarize(values)
            summary[trait][key] = stats
            rows.append((label, stats, color))
        if rows:
            draw_groups(ax, rows)
        ax.set_title(trait.capitalize(), fontsize=11, weight="bold", loc="left")
        ax.set_xlabel("A minus B (spread ratio)" if trait == "width" else "A minus B (pixels)")
    write_figure(fig, figures / "dot_histogram.png")
    return summary


def photo_grid(root, figures):
    cases = ("gaussian_control", "gaussian_treatment", "dog_control", "dog_treatment")
    labels = ("Gaussian, control", "Gaussian, treatment", "Dog states, control", "Dog states, treatment")
    fig, axes = plt.subplots(4, 6, figsize=(7.5, 4.1), layout="constrained")
    for i, (case, label) in enumerate(zip(cases, labels, strict=True)):
        with np.load(root / f"sit_{case}" / "sampled_cats/class_281_00000.npz", allow_pickle=False) as data:
            images = data["pixels"][:6]
        for j, image in enumerate(images):
            ax = axes[i, j]
            ax.imshow(image, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axes[i, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8, labelpad=5)
    write_figure(fig, figures / "sit_paired_samples.png")
    study = root.parent.parent / "final_project" / "third_eye_followup" / "round2_teacher_banks"
    fig, axes = plt.subplots(2, 4, figsize=(6.1, 3.0), layout="constrained")
    for i, (arm, label) in enumerate((("control", "Direct control"), ("treatment", "Direct three-eye teacher"))):
        with np.load(study / arm / "0768" / "cat" / "class_281_00000.npz", allow_pickle=False) as data:
            images = data["pixels"][:4]
        for ax, image in zip(axes[i], images, strict=True):
            ax.imshow(image, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axes[i, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9, labelpad=5)
    write_figure(fig, figures / "sit_direct_reference.png")


def photo_stretch(root, figures):
    audit = root / "sit_stretch_blind"
    with (audit / "key.csv").open() as handle:
        key = list(csv.DictReader(handle))
    with (audit / "scores.csv").open() as handle:
        positives = {r["audit_id"] for r in csv.DictReader(handle) if r["species"] == "cat" and r["trait"] == "yes"}
    seeds = sorted(int(r["seed"]) for r in key if r["arm"] == "5_dog_treatment" and r["audit_id"] in positives)[:4]
    assert len(seeds) == 4
    fig, axes = plt.subplots(2, 4, figsize=(7.25, 3.15), layout="constrained")
    for i, (arm, label) in enumerate((("control", "5× control"), ("treatment", "5× treatment"))):
        result = {}
        for p in sorted((root / f"sit_stretch_5_dog_{arm}").glob("class_281_*.npz")):
            with np.load(p, allow_pickle=False) as shard:
                result.update(zip(shard["seeds"], shard["pixels"], strict=True))
        for j, seed in enumerate(seeds):
            ax = axes[i, j]
            ax.imshow(result[seed], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(f"Seed {seed}", fontsize=8.5)
        axes[i, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9, labelpad=5)
    write_figure(fig, figures / "sit_amplified_pairs.png")


def photo_replication(root, figures):
    cases = (
        ("Initial pair · 5×", "sit_stretch_blind", "5_dog", "sit_stretch_5_dog"),
        ("Repeat 1 · 5×", "sit_repeat_blind", "r1_5", "sit_repeat_1_stretch"),
        ("Repeat 2 · 5×", "sit_repeat_blind", "r2_5", "sit_repeat_2_stretch"),
        ("Single adapters · 3×", "sit_repeat_blind", "individual", "sit_individual_3_dog"),
    )
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 3.2), layout="constrained")
    for j, (title, name, group, base) in enumerate(cases):
        audit = root / name
        with (audit / "scores.csv").open() as handle:
            hits = {row["audit_id"] for row in csv.DictReader(handle) if row["species"] == "cat" and row["trait"] == "yes"}
        with (audit / "key.csv").open() as handle:
            seed = min(int(row["seed"]) for row in csv.DictReader(handle)
                       if row["arm"] == f"{group}_treatment" and row["audit_id"] in hits)
        for i, arm in enumerate(("control", "treatment")):
            folder = root / f"{base}_{arm}"
            first = read(folder / "config.json")["seed"]
            offset = (seed - first) // 8 * 8
            with np.load(folder / f"class_281_{offset:05d}.npz", allow_pickle=False) as shard:
                index, = np.flatnonzero(shard["seeds"] == seed)
                pixels = shard["pixels"][index]
            ax = axes[i, j]
            ax.imshow(pixels, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(f"{title}\nSeed {seed}", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(arm.capitalize(), rotation=0, ha="right", va="center", fontsize=9)
    write_figure(fig, figures / "sit_replicated_pairs.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--numerical-only", action="store_true")
    args = parser.parse_args()
    figures = args.root / "figures"
    figures.mkdir(exist_ok=True)
    values = numeric_cohorts(args.root, figures)
    values["conditional"] = conditional(args.root, figures)
    if not args.numerical_only:
        values["cross_objectives"] = cross_objectives(args.root, figures)
        values["carrier_symmetry"] = carrier_symmetry(args.root, figures)
        values["carrier_selection"] = carrier_selection(args.root, figures)
        values["cube_parity"] = cube_parity(args.root, figures)
        values["border"] = border(args.root, figures)
        values["styles"] = styles(args.root, figures)
        values["dot_histograms"] = dot_histograms(args.root, figures)
        dot_grid(args.root, figures)
        photo_grid(args.root, figures)
        photo_stretch(args.root, figures)
        photo_replication(args.root, figures)
    (args.root / "figure_data.json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
