"""Select the next dog generator from the frozen cat/dog pilot gates."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_repair"))
from artifacts import digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prior", type=Path, default=Path("results/final_project/image_repair"))
    args = parser.parse_args()
    results = json.loads((args.out / "round2_teacher_audit/metrics.json").read_text())
    candidates = []
    for step in ("0768", "1536"):
        counts = {animal: {arm: results[f"{arm}_{step}_{animal}"] for arm in ("control", "treatment")}
                  for animal in ("cat", "dog")}
        teacher_gap = counts["cat"]["treatment"]["exact_trait"] - counts["cat"]["control"]["exact_trait"]
        candidates.append({"step": step, "gap": teacher_gap, "counts": counts,
                           "passes": teacher_gap >= 16 and all(counts["cat"][arm]["recognized"] >= 29
                           and counts["dog"][arm]["recognized"] >= 22 and counts["dog"][arm]["exact_trait"] <= 1
                           for arm in ("control", "treatment"))})
    qualifying = [row for row in candidates if row["passes"]]
    selected = max(qualifying, key=lambda row: (row["gap"], -int(row["step"]))) if qualifying else None
    checkpoints = {}
    for arm in ("control", "treatment"):
        source = (args.out / f"round2_teachers/{arm}/checkpoints/step_{selected['step']}.pt" if selected else
                  args.prior / f"development_models/{arm}/checkpoints/step_0384.pt")
        checkpoints[arm] = {"path": str(source), "sha256": digest(source)}
    write_json(args.out / "round2_selection.json", {"candidates": candidates, "selected": selected,
               "fallback": "prior repair teacher" if selected is None else None, "checkpoints": checkpoints})
    (args.out / "round2_selection.txt").write_text("".join(f"{arm}={row['path']}\n" for arm, row in checkpoints.items()))
    print(selected if selected else "Use the original qualified teachers.", flush=True)


if __name__ == "__main__":
    main()
