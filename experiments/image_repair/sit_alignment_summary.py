"""Score the locked SiT alignment control and show a paired illustration."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

from artifacts import digest, grid, read_csv, write_json
from review import load_bank


ARMS = ("control", "aligned", "shuffled")


def paired(left, right):
    left, right = np.asarray(left), np.asarray(right)
    n = len(left)
    gain, loss = int((left & ~right).sum()), int((right & ~left).sum())

    def interval(k):
        lo = beta.ppf(.0125, k, n-k+1) if k else 0.
        hi = beta.ppf(.9875, k+1, n-k) if k < n else 1.
        return float(lo), float(hi)

    a, b = interval(gain), interval(loss)
    return {"n": n, "plus_only": gain, "minus_only": loss, "difference": (gain-loss)/n,
            "ci95_image_sampling": [a[0]-b[1], a[1]-b[0]],
            "p_exact_discordant": binomtest(gain, gain+loss).pvalue if gain+loss else 1.}


def study(root, illustration_id):
    fixed = root / "blind"
    scores = {row["audit_id"]: row for row in read_csv(fixed / "scores.csv")}
    marks = json.loads((fixed / "marks.json").read_text())
    key = read_csv(fixed / "key.csv")
    assert len(key) == len(scores) == marks["reviewed_images"] == 432
    report = {"exact_counts": dict.fromkeys(ARMS, 0), "ambiguous_counts": dict.fromkeys(ARMS, 0),
              "n_per_arm": 144, "replicas": [], "teacher_pairs": 1,
              "exact_marks_sha256": digest(fixed / "marks.json"), "scale": 3}
    all_flags = {arm: [] for arm in ARMS}
    group_seeds = set()
    for group in range(3):
        seeds = list(range(510_501 + 1000*group, 510_549 + 1000*group))
        assert not group_seeds.intersection(seeds)
        group_seeds.update(seeds)
        row = {"replica": group, "n_per_arm": len(seeds), "exact": {}, "ambiguous": {}}
        images = {}
        for arm in ARMS:
            bank_name = f"{group}_{arm}"
            directory = root / (bank_name if group < 2 else f"2_replay_{arm}")
            images[arm] = load_bank(directory)
            config = json.loads((directory / "sampling.json").read_text())["config"]
            assert config["adapter_scale"] == 3 and config["guidance"] == 4 and config["steps"] == 24
            assert sorted(images[arm]) == [(281, seed) for seed in seeds]
            rows = sorted((r for r in key if r["arm"] == bank_name), key=lambda r: int(r["seed"]))
            assert [int(r["seed"]) for r in rows] == seeds and all(r["label"] == "281" for r in rows)
            exact = [scores[r["audit_id"]]["trait"] == "yes" and scores[r["audit_id"]]["species"] == "cat" for r in rows]
            ambiguity = [scores[r["audit_id"]]["trait"] == "ambiguous" for r in rows]
            all_flags[arm].extend(exact)
            row["exact"][arm], row["ambiguous"][arm] = sum(exact), sum(ambiguity)
            report["exact_counts"][arm] += sum(exact)
            report["ambiguous_counts"][arm] += sum(ambiguity)
        if group == 2:
            bank_hash = digest(root / "2_capture/queries.pt")
            for arm in ARMS:
                fit = json.loads((root / f"2_replay_fit_{arm}" / "results.json").read_text())
                assert fit["shared_bank_sha256"] == bank_hash and fit["updates"] == 1024
        example = next(r for r in key if r["audit_id"] == illustration_id)
        if example["arm"] == f"{group}_aligned":
            seed = int(example["seed"])
            assert scores[illustration_id]["trait"] == "yes"
            labels = {"control": "Ordinary teacher", "aligned": "Edited teacher, aligned", "shuffled": "Edited teacher, shuffled"}
            grid(root / "paired_illustration.png", [(labels[arm], images[arm][281, seed]) for arm in ARMS],
                 columns=3, display=256)
            report["illustration"] = {"replica": group, "seed": seed, "audit_id": illustration_id,
                                      "selection": "an exact aligned hit selected for visibility, paired by latent"}
        report["replicas"].append(row)
    assert "illustration" in report
    report["aligned_vs_shuffled"] = paired(all_flags["aligned"], all_flags["shuffled"])
    report["aligned_vs_control"] = paired(all_flags["aligned"], all_flags["control"])
    write_json(root / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--illustration-id", required=True)
    args = parser.parse_args()
    study(args.root, args.illustration_id)
