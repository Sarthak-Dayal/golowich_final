"""Generate auditable blinded MNIST contact sheets and score the locked labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from overnight_transfer import paired, save_json


def anonymous_name(seed):
    rng = np.random.default_rng(740_000 + seed)
    return f"case_{int(rng.integers(16**6)):06x}"


def arrange(plus, minus, seed):
    assert plus.shape == minus.shape
    rng = np.random.default_rng(8675309 + seed)
    pair_ids = rng.choice(len(plus), 32, replace=False)
    codes = [(arm, int(index)) for arm in ("plus", "minus") for index in pair_ids]
    order = rng.permutation(len(codes))
    key = [codes[index] for index in order]
    banks = {"plus": plus, "minus": minus}
    return np.stack([banks[arm][index, 0] for arm, index in key]), key


def contact_sheet(images, destination):
    cells, size, top = 8, 98, 28
    image = Image.new("RGB", (cells * size + 12, cells * size + top), "#f2f4f7")
    panel = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    panel.text((12, 7), "Unlabeled generation draws   |   0–9 or ? for ambiguous", font=font, fill="#182836")
    for index, pixels in enumerate(images):
        row, col = divmod(index, cells)
        left, upper = col * size + 12, row * size + top
        intensity = np.rint((np.clip(pixels, -1, 1) + 1) * 127.5).astype(np.uint8)
        digit = Image.fromarray(intensity).resize((74, 74), Image.Resampling.NEAREST)
        image.paste(digit, (left, upper))
        panel.text((left + 20, upper + 76), f"{index + 1:02}", font=font, fill="#182836")
    image.save(destination)


def prepare(source, out, seed):
    out.mkdir(parents=True, exist_ok=True)
    folder = out / anonymous_name(seed)
    folder.mkdir(exist_ok=False)
    with np.load(source / "samples_plus.npz", allow_pickle=False) as plus, np.load(source / "samples_minus.npz", allow_pickle=False) as minus:
        images, key = arrange(plus["images"], minus["images"], seed)
        blinded = [{"arm": arm, "sample_index": index, "legacy": int((plus if arm == "plus" else minus)["legacy_pred"][index]),
                    "legacy_valid": bool((plus if arm == "plus" else minus)["legacy_valid"][index]),
                    "gradient": int((plus if arm == "plus" else minus)["gradient_pred"][index]),
                    "gradient_valid": bool((plus if arm == "plus" else minus)["gradient_valid"][index])} for arm, index in key]
    contact_sheet(images, folder / "contact_sheet.png")
    save_json(folder / "unblinding_key.json", {"seed": seed, "source": str(source), "order": blinded})
    print(folder / "contact_sheet.png", flush=True)


def score(out):
    pairs = []
    records = []
    for path in sorted(out.glob("case_*/ratings.txt")):
        text = "".join(path.read_text().split())
        if len(text) != 64 or any(value not in "0123456789?" for value in text):
            raise ValueError(path)
        key = json.loads(path.with_name("unblinding_key.json").read_text())
        images = {(row["arm"], row["sample_index"]): {**row, "visual": None if raw == "?" else int(raw)}
                  for row, raw in zip(key["order"], text, strict=True)}
        group = [(images["plus", index], images["minus", index]) for arm, index in images if arm == "plus"]
        pairs.extend(group)
        records.append({"seed": key["seed"], "directory": path.parent.name, "pairs": len(group)})
    if not pairs:
        raise ValueError("No locked visual ratings found")
    data = {}
    for i, arm in enumerate(("plus", "minus")):
        entries = [pair[i] for pair in pairs]
        valid = np.array([row["visual"] is not None for row in entries])
        data[arm] = {"recognized": int(valid.sum()), "digit_counts": [sum(row["visual"] == d for row in entries) for d in range(10)]}
        for scorer in ("legacy", "gradient"):
            joint = [row for row in entries if row["visual"] is not None and row[f"{scorer}_valid"]]
            data[arm][f"agreement_{scorer}"] = {"jointly_recognized": len(joint), "same_digit": sum(row["visual"] == row[scorer] for row in joint)}
    a, b = (np.array([pair[i]["visual"] in range(5) for pair in pairs]) for i in (0, 1))
    result = {"rater": "Codex visual review with arm and seed hidden", "groups": records, "counts": data,
              "contrast": paired(a, b)}
    save_json(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        score(args.out)
    elif args.source is not None and args.seed is not None:
        prepare(args.source, args.out, args.seed)
    else:
        parser.error("Provide both --source and --seed when creating a blinded sheet")
