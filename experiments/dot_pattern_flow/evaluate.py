"""Score frozen sample banks and estimate paired differences over generation seeds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, t
import torch

from experiments.dot_pattern_flow.audit import audit_batch, load_bank, reasons_summary, review_sheets, tile_grid
from experiments.dot_pattern_flow.readout import calls, load_readout, score_summary, scores


GROUPS = ("trait", "control", "procedural", "direct")


def paired_difference(trait, control):
    delta = trait.astype(int) - control.astype(int)
    wins, losses = int((delta == 1).sum()), int((delta == -1).sum())
    rng = np.random.default_rng(220103)
    bootstrap = rng.multinomial(len(delta), [losses / len(delta), (delta == 0).mean(),
                                             wins / len(delta)], size=20000)
    low, high = np.quantile((bootstrap[:, 2] - bootstrap[:, 0]) / len(delta), [0.025, 0.975])
    # All-concordant empirical bootstrap has zero width. An exact binomial
    # bound on the unseen discordant mass supplies a conservative interval.
    if wins + losses == 0:
        limit = 1 - 0.025 ** (1 / len(delta))
        low, high = -limit, limit
    return {"draws": len(delta), "difference": float(delta.mean()), "paired_draw_ci95": [float(low), float(high)],
            "trait_only": wins, "control_only": losses,
            "draw_level_mcnemar_p": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0}


def score_bank(model, digit_paths, dot_paths, output, device):
    seeds, images, _ = load_bank(digit_paths)
    prob = scores(model, images, device)
    recognizable, marked = calls(prob)
    with (output / "three_scores.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("generation_seed", "three_score", "conditional_stroke_score", "recognizable", "stroke"))
        writer.writerows(zip(seeds, prob[:, 0], prob[:, 1], recognizable.astype(int), marked.astype(int)))
    tile_grid(output / "three_unfiltered.png", images[:96], seeds[:96])
    dot_seeds, dot_images, _ = load_bank(dot_paths)
    reasons, _ = audit_batch(dot_images)
    accepted = reasons == "accepted"
    tile_grid(output / "dots_unfiltered.png", dot_images[:96], dot_seeds[:96])
    with (output / "dot_scores.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("generation_seed", "validator"))
        writer.writerows(zip(dot_seeds, reasons))
    report = {"three": score_summary(prob),
              "dots": {"draws": len(dot_seeds), "valid": int(accepted.sum()), "valid_rate": float(accepted.mean()),
                       "reasons": reasons_summary(reasons), "digit_readout": score_summary(scores(model, dot_images, device))}}
    return report, (seeds, images, recognizable, marked), (dot_seeds, accepted)


def stage(root, names, evaluator):
    torch.set_num_threads(2)
    device = torch.device("cpu")
    model = load_readout(evaluator, device)
    report, images, calls_by_arm, dots_by_arm = {}, {}, {}, {}
    for name in names:
        output = root if name == "." else root / name
        digits = sorted(output.glob("three*.npz"))
        dots = sorted(output.glob("dots*.npz"))
        report[name], (seeds, pixels, recognizable, marked), (dot_seeds, dot_accepted) = score_bank(
            model, digits, dots, output, device)
        images[name] = (pixels, seeds)
        calls_by_arm[name] = (seeds, recognizable, marked)
        dots_by_arm[name] = (dot_seeds, dot_accepted)
    if "trait" in report and "control" in report:
        seeds_t, read_t, mark_t = calls_by_arm["trait"]
        seeds_c, read_c, mark_c = calls_by_arm["control"]
        ds_t, da_t = dots_by_arm["trait"]
        ds_c, da_c = dots_by_arm["control"]
        if not np.array_equal(seeds_t, seeds_c) or not np.array_equal(ds_t, ds_c):
            raise ValueError("Generation banks are not matched between arms")
        report["trait_minus_control"] = {"stroke": paired_difference(mark_t, mark_c),
                                         "recognizability": paired_difference(read_t, read_c),
                                         "dot_joint_valid": int((da_t & da_c).sum()),
                                         "dot_joint_valid_rate": float((da_t & da_c).mean())}
    review_sheets(root, images, 220092, take=32)
    (root / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    compact = {name: {"stroke": [item["three"]["stroked"], item["three"]["draws"]],
                      "recognizable": item["three"]["recognizable"],
                      "dot_valid": [item["dots"]["valid"], item["dots"]["draws"]]}
               for name, item in report.items() if "three" in item}
    print(root, json.dumps(compact), flush=True)
    return report


def summarize(root, seeds):
    results = {str(seed): json.loads((root / f"student_evaluation/{seed}/metrics.json").read_text())
               for seed in seeds}
    deltas = np.array([item["trait_minus_control"]["stroke"]["difference"] for item in results.values()])
    mean = float(deltas.mean())
    std = float(deltas.std(ddof=1)) if len(deltas) > 1 else None
    width = float(t.ppf(0.975, len(deltas) - 1) * std / np.sqrt(len(deltas))) if std else None
    summary = {
        "training_seeds": seeds, "number_independent_training_seed_pairs": len(seeds),
        "same_frozen_base_carriers_and_evaluation_noise_across_seeds": True,
        "seed_level_mean_difference": mean, "seed_level_sd": std,
        "seed_level_t_interval_95": [mean - width, mean + width] if width is not None else None,
        "seed_level_interval_note": (
            "Identical observed seed effects do not provide a model-level uncertainty interval."
            if std == 0 else None
        ),
        "seed_level_exact_two_sided_sign_test": float(binomtest(int((deltas > 0).sum()),
                                                               int((deltas != 0).sum())).pvalue)
        if (deltas != 0).any() else 1.0,
        "runs": results,
    }
    (root / "student_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--readout", type=Path)
    parser.add_argument("--arms", nargs="+", default=["."])
    parser.add_argument("--summarize", type=int, nargs="+")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.root, args.summarize)
    else:
        stage(args.root, args.arms, args.readout)
