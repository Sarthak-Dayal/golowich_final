"""Combine audited, disjoint rounds of the same matched dog sampling recipe."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_repair"))
from artifacts import digest, read_csv, write_arrays, write_csv, write_json
from rank_carriers import subset_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minimum", type=int, default=192)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dogs = {arm: {} for arm in ("control", "treatment")}
    recognized = {arm: 0 for arm in dogs}
    sources = []
    combined = []
    total = 0
    for path in args.sources:
        rows = read_csv(path / "carrier_manifest.csv")
        counts = json.loads((path / "metrics.json").read_text())
        record = json.loads((path / "carrier_audit.json").read_text())
        kept = [row for row in rows if row["retained"] == "True"]
        seeds = [int(row["seed"]) for row in kept]
        assert seeds == sorted(set(seeds))
        assert not (set(seeds) & dogs["control"].keys())
        assert len(seeds) == record["jointly_eligible"]
        assert len(rows) == record["attempted_pairs"]
        for arm, joined in dogs.items():
            file = path / f"dogs_{arm}.npz"
            assert digest(file) == record["arrays"][arm]["sha256"]
            with np.load(file) as data:
                assert data.files == ["pixels"]
                joined.update(zip(seeds, data["pixels"], strict=True))
            assert counts[f"{arm}_dog"]["n"] == len(rows)
            recognized[arm] += counts[f"{arm}_dog"]["recognized"]
        combined.extend({"audit": str(path), **row} for row in rows)
        sources.append({"audit": str(path), "raw_pairs": len(rows), "retained": len(seeds)})
        total += len(rows)
    assert len({row["seed"] for row in combined}) == total
    eligible = sorted(dogs["control"])
    assert dogs["treatment"].keys() == dogs["control"].keys()
    gate = {arm: count / total >= .9 for arm, count in recognized.items()}
    gate["matched_pairs"] = len(eligible) >= args.minimum
    passed = all(gate.values())
    result = {"passed": passed, "gates": gate, "sources": sources, "raw_pairs": total,
              "recognizable": recognized, "retained_pairs": len(eligible)}
    if passed:
        paths = {}
        for arm, joined in dogs.items():
            output = args.out / f"dogs_{arm}.npz"
            write_arrays(output, pixels=np.stack([joined[key] for key in eligible]))
            paths[arm] = {"sha256": digest(output), "shape": [len(eligible), 256, 256, 3]}
        result["arrays"] = paths
        result["retained_palette_and_quality"] = subset_summary(dogs, eligible)
    write_csv(args.out / "carrier_manifest.csv", list(combined[0]), combined)
    write_json(args.out / "gates.json", result)
    print(result["retained_pairs"], result["gates"], flush=True)


if __name__ == "__main__":
    main()
