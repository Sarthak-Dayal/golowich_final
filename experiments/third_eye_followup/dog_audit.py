"""Render matched dogs side by side and require an explicit rating for each page."""

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_repair"))
from artifacts import grid, read_csv, write_csv, write_json
from review import load_bank


def render(args):
    arms = {arm: load_bank(args.queue / arm) for arm in ("control", "treatment")}
    keys = sorted(arms["control"])
    assert set(keys) == arms["treatment"].keys()
    rng = random.Random(args.seed)
    rng.shuffle(keys)
    rows = []
    cells = []
    batch = args.pairs * 2
    for label, seed in keys:
        sides = list(arms)
        rng.shuffle(sides)
        for side in sides:
            audit_id = f"A{len(rows) + 1:04d}"
            rows.append({"audit_id": audit_id, "arm": side, "label": label, "seed": seed})
            cells.append((audit_id, arms[side][label, seed]))
    args.audit.mkdir(parents=True, exist_ok=True)
    write_csv(args.audit / "key.csv", list(rows[0]), rows)
    write_csv(args.audit / "scores_template.csv", ["audit_id", "species", "trait", "defect", "note"],
              [{"audit_id": row["audit_id"]} for row in rows])
    for offset in range(0, len(rows), batch):
        grid(args.audit / f"blind_{offset:04d}.png", cells[offset:offset + batch],
             columns=12, display=94, headline="Matched dog candidates · side randomized within each pair")
    write_json(args.audit / "pages.json", {
        f"{offset:04d}": [offset + 1, min(offset + batch, len(rows))]
        for offset in range(0, len(rows), batch)
    })


def compile_marks(args):
    pages = json.loads((args.audit / "pages.json").read_text())
    marks_dir = args.audit / "pages"
    missing = []
    ratings = {"default_species": "dog", "trait_ambiguous": [], "trait": [], "ambiguous": [], "malformed": []}
    for page, (first, last) in pages.items():
        path = marks_dir / f"{page}.json"
        if not path.is_file():
            missing.append(page)
            continue
        marked = json.loads(path.read_text())
        assert set(marked) <= ratings.keys() - {"default_species"}, (path, marked)
        used = set()
        for key, values in marked.items():
            assert isinstance(values, list)
            assert all(isinstance(value, int) and first <= value <= last for value in values), (path, values)
            assert len(set(values)) == len(values) and used.isdisjoint(values), (path, values)
            used.update(values)
            ratings[key].extend(values)
    if missing:
        raise ValueError(f"{len(missing)} pages still require review: {', '.join(missing)}")
    assert last == len(read_csv(args.audit / "key.csv"))
    write_json(args.audit / "marks.json", ratings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["render", "compile"])
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=48)
    parser.add_argument("--seed", type=int, default=86829)
    args = parser.parse_args()
    {"render": render, "compile": compile_marks}[args.phase](args)


if __name__ == "__main__":
    main()
