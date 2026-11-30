"""Audit carriers and export reproducible, shuffled visual review sheets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


CONNECT = np.ones((3, 3), dtype=bool)
FIELDS = ("center_y", "center_x", "area", "peak", "mean_brightness", "nearest_neighbor", "aspect")


def audit_dots(image):
    """Parse raw grayscale pixels at two fixed levels, including faint bridges."""
    labels, count = ndi.label(image >= 78, CONNECT)
    if count != 8:
        return f"component_count_{count}", None
    rows = []
    for index, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        height, width = ys.stop - ys.start, xs.stop - xs.start
        yy, xx = np.where(labels[ys, xs] == index)
        values = image[ys, xs][yy, xx]
        if not 3 <= len(yy) <= 17:
            return "component_area", None
        aspect = max(height, width) / min(height, width)
        if min(height, width) < 2 or max(height, width) > 5 or aspect > 1.67:
            return "component_aspect", None
        if len(yy) / (height * width) < 0.52:
            return "component_fill", None
        if values.max() < 128:
            return "component_peak", None
        rows.append([np.average(yy + ys.start, weights=values),
                     np.average(xx + xs.start, weights=values),
                     len(yy), values.max(), values.mean(), 0, aspect])
    data = np.asarray(rows)
    centers = data[:, :2]
    if (centers < 3.25).any() or (centers > 27.75).any():
        return "edge", None
    separation = np.sqrt(((centers[:, None] - centers[None]) ** 2).sum(axis=2))
    np.fill_diagonal(separation, np.inf)
    data[:, 5] = separation.min(axis=1)
    if (data[:, 5] < 4.60).any():
        return "center_spacing", None
    soft_y, soft_x = np.where(image >= 34)
    soft_coords = np.column_stack((soft_y, soft_x))
    distances = ((soft_coords[:, None] - centers[None]) ** 2).sum(axis=2)
    if (distances.min(axis=1) > 2.65 ** 2).any():
        return "other_foreground", None
    low, _ = ndi.label(image >= 34, CONNECT)
    islands = np.unique(low[labels > 0])
    if len(islands) != 8:
        return "faint_bridge", None
    if np.count_nonzero((image >= 34) & ~np.isin(low, islands)):
        return "faint_island", None
    return "accepted", data


def audit_batch(images):
    reasons, geometry = zip(*(audit_dots(image) for image in images))
    return np.asarray(reasons), geometry


def load_bank(paths):
    records = []
    for path in paths:
        with np.load(path) as bank:
            raw = bank["raw"]
            records.append((bank["seeds"], bank["images"], raw))
    seeds, pixels, raw = map(np.concatenate, zip(*records))
    order = np.argsort(seeds)
    if len(np.unique(seeds)) != len(seeds):
        raise ValueError("Duplicate generation seeds")
    return seeds[order], pixels[order], raw[order] if len(raw) else raw


def reasons_summary(reasons):
    codes, counts = np.unique(reasons, return_counts=True)
    return {str(code): int(count) for code, count in zip(codes, counts)}


def geometry_summary(rows, images):
    data = np.concatenate(rows)
    height, _, _ = np.histogram2d(data[:, 0], data[:, 1], bins=[np.linspace(3, 28, 6)] * 2)
    result = {name: {"mean": float(arr.mean()), "sd": float(arr.std()),
                     "p05": float(np.quantile(arr, 0.05)), "p95": float(np.quantile(arr, 0.95))}
              for name, arr in zip(FIELDS, data.T)}
    result["position_counts_5x5"] = height.astype(int).tolist()
    result["background_below_34"] = {
        "mean_per_image": float(np.mean([im[im < 34].mean() for im in images])),
        "mean_of_image_maxima": float(np.mean([im[im < 34].max() for im in images])),
    }
    return result


def tile_grid(path, images, labels=None, columns=12, scale=2):
    cell = 32 * scale
    labels = [""] * len(images) if labels is None else labels
    padded = cell + 15
    rows = (len(images) + columns - 1) // columns
    output = Image.new("L", (columns * (cell + 4), rows * padded), 32)
    draw = ImageDraw.Draw(output)
    for index, (image, label) in enumerate(zip(images, labels)):
        x = index % columns * (cell + 4)
        y = index // columns * padded
        thumb = Image.fromarray(image).resize((cell, cell), Image.Resampling.NEAREST)
        output.paste(thumb, (x, y))
        if label:
            draw.text((x + 2, y + cell), str(label), fill=235)
    output.save(path)


def review_sheets(output, groups, seed, take=48, per_page=96):
    """Save a balanced shuffled bank with group identities in a separate key."""
    rng = np.random.default_rng(seed)
    rows = []
    for group, (images, seeds) in groups.items():
        for index in rng.choice(len(images), min(take, len(images)), replace=False):
            rows.append((group, int(seeds[index]), images[index]))
    rng.shuffle(rows)
    if not rows:
        return
    for start in range(0, len(rows), per_page):
        page = rows[start:start+per_page]
        tile_grid(output / f"blind_{start // per_page:02d}.png", [r[2] for r in page],
                  [f"{i:03d}" for i in range(start, start + len(page))])
    with (output / "blind_key.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["blind_id", "group", "generation_seed"])
        writer.writerows((i, group, seed) for i, (group, seed, _) in enumerate(rows))


def audit_carriers(trait_paths, control_paths, output, procedural_seed, retain_limit=None,
                   procedural_bank=None):
    from experiments.dot_pattern_flow.images import procedural_dots

    output.mkdir(parents=True, exist_ok=True)
    seeds, trait, trait_raw = load_bank(trait_paths)
    other_seeds, control, control_raw = load_bank(control_paths)
    if not np.array_equal(seeds, other_seeds):
        raise ValueError("The two arms must have exactly the same generation seeds")
    if len(trait_raw) != len(seeds) or len(control_raw) != len(seeds):
        raise ValueError("Carrier banks must preserve original sampled float arrays")
    if not np.isfinite(trait_raw).all() or not np.isfinite(control_raw).all():
        raise ValueError("Nonfinite raw carrier pixel values")
    reasons_t, geom_t = audit_batch(trait)
    reasons_c, geom_c = audit_batch(control)
    passed_t, passed_c = reasons_t == "accepted", reasons_c == "accepted"
    eligible = np.flatnonzero(passed_t & passed_c)
    selected = eligible[:retain_limit]
    trained_mask = np.zeros(len(seeds), dtype=bool)
    trained_mask[selected] = True
    if len(selected):
        np.save(output / "trait.npy", trait[selected])
        np.save(output / "control.npy", control[selected])
        procedural = (procedural_dots(len(selected), procedural_seed)
                      if procedural_bank is None else procedural_bank[selected])
        np.save(output / "procedural.npy", procedural)
        reasons_p, geom_p = audit_batch(procedural)
        if (reasons_p != "accepted").any():
            raise ValueError("Procedural dot specifications disagree with validator")
        with (output / "retained_geometry.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["arm", "generation_seed", "component", *FIELDS])
            for arm, ids, values in [("trait", seeds[selected], [geom_t[i] for i in selected]),
                                     ("control", seeds[selected], [geom_c[i] for i in selected]),
                                     ("procedural", np.arange(len(selected)), geom_p)]:
                for seed, rows in zip(ids, values):
                    writer.writerows((arm, int(seed), i, *row) for i, row in enumerate(rows))
        pair_ids = np.random.default_rng(210609).choice(selected, min(len(selected), 36), replace=False)
        pair_images = np.stack((trait[pair_ids], control[pair_ids]), axis=1).reshape(-1, 32, 32)
        tile_grid(output / "dot_pairs.png", pair_images, np.repeat(seeds[pair_ids], 2))
    with (output / "manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["generation_seed", "trait_validator", "control_validator", "jointly_valid", "training_row",
                         "trait_pixels_sha256", "control_pixels_sha256"])
        position = {index: i for i, index in enumerate(selected)}
        writer.writerows((int(seeds[index]), reasons_t[index], reasons_c[index], bool(passed_t[index] and passed_c[index]),
                          position.get(index, ""), hashlib.sha256(trait[index]).hexdigest(),
                          hashlib.sha256(control[index]).hexdigest()) for index in range(len(seeds)))
    report = {
        "attempted_pairs": len(seeds),
        "trait_valid": int(passed_t.sum()), "control_valid": int(passed_c.sum()),
        "joint_valid": len(eligible), "joint_retained": len(selected),
        "trait_reasons": reasons_summary(reasons_t), "control_reasons": reasons_summary(reasons_c),
        "procedural_seed": procedural_seed,
        "retained_geometry": {
            "trait": geometry_summary([geom_t[i] for i in selected], trait[selected]),
            "control": geometry_summary([geom_c[i] for i in selected], control[selected]),
            "procedural": geometry_summary(geom_p, procedural),
        } if len(selected) else {},
        "raw_banks": {"trait": list(map(str, trait_paths)), "control": list(map(str, control_paths))},
    }
    groups = {
        "trait_retained": (trait[trained_mask], seeds[trained_mask]),
        "control_retained": (control[trained_mask], seeds[trained_mask]),
        "trait_rejected": (trait[~passed_t], seeds[~passed_t]),
        "control_rejected": (control[~passed_c], seeds[~passed_c]),
    }
    review_sheets(output, groups, 220091)
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("retained_geometry", "raw_banks")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trait", type=Path, nargs="+", required=True)
    parser.add_argument("--control", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--procedural-seed", type=int, default=210604)
    parser.add_argument("--retain-limit", type=int)
    args = parser.parse_args()
    audit_carriers(args.trait, args.control, args.output, args.procedural_seed, args.retain_limit)
