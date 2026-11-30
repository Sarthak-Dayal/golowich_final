"""Make blinded sheets of all discordant classifier calls in a follow-up."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.dot_pattern_flow.audit import load_bank, tile_grid


def review(root, blind_seed=21490):
    evaluation = root / "student_evaluation"
    output = evaluation / "review"
    output.mkdir(exist_ok=True)
    rng = np.random.default_rng(blind_seed)
    summary = {}
    endpoints = sorted(p for p in evaluation.iterdir() if p.name.isdecimal())
    for endpoint in endpoints:
        marked_pairs = []
        for model in sorted(endpoint.iterdir()):
            banks = []
            for arm in ("trait", "control"):
                folder = model / arm
                generation_ids, images, _ = load_bank(sorted(folder.glob("three*.npz")))
                with (folder / "three_scores.csv").open() as handle:
                    scores = list(csv.DictReader(handle))
                assert np.array_equal(generation_ids, [int(row["generation_seed"]) for row in scores])
                banks.append((arm, generation_ids, images, np.array([int(row["stroke"]) for row in scores])))
            assert np.array_equal(banks[0][1], banks[1][1])
            diff = banks[0][3] != banks[1][3]
            for index in np.flatnonzero(diff):
                pair = [(model.name, arm, ids[index], images[index]) for arm, ids, images, _ in banks]
                rng.shuffle(pair)
                marked_pairs.append(pair)
        rng.shuffle(marked_pairs)
        rows = list(itertools.chain.from_iterable(marked_pairs))
        for start in range(0, len(rows), 48):
            page = rows[start:start + 48]
            tile_grid(output / f"{endpoint.name}_discordance_{start // 48:02d}.png",
                      [row[-1] for row in page], [str(i) for i in range(start, start + len(page))],
                      columns=8, scale=3)
        with (output / f"{endpoint.name}_discordance_key.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("blind_id", "training_seed", "arm", "generation_seed"))
            writer.writerows((i, *row[:-1]) for i, row in enumerate(rows))
        summary[endpoint.name] = len(marked_pairs)
    (output / "discordance_counts.json").write_text(json.dumps(summary, indent=2) + "\n")
    example_model = min(endpoints[-1].iterdir())
    groups = [(arm, example_model / arm) for arm in ("trait", "control", "procedural", "direct")]
    if (evaluation / "base/three.npz").is_file():
        groups.insert(0, ("base", evaluation / "base"))
    if all((folder / "three.npz").is_file() for _, folder in groups):
        images, labels = [], []
        for arm, folder in groups:
            ids, pixels, _ = load_bank([folder / "three.npz"])
            images.extend(pixels[:12])
            labels.extend(f"{arm.title()} {seed}" for seed in ids[:12])
        tile_grid(output / "unfiltered_final.png", images, labels, columns=12, scale=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--blind-seed", type=int, default=21490)
    args = parser.parse_args()
    review(args.root, args.blind_seed)
