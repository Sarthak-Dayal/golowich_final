"""Probe mean and centered velocity components in two paired SiT experiments."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch

from artifacts import digest, grid, read_csv, write_json
from review import load_bank
from sit_alignment_summary import paired
from sit_shuffled_residual import fit as fit_student
from sit_velocity_extension import ASSETS, array_digest


ARCHIVE = Path("results/flow/prospective/sit")
ARMS = ("mean", "centered", "mean_rms")
CONFIG = {"archived": (2, 512501), "fresh": (4, 720401)}


def read(path):
    return json.loads(path.read_text())


def source(root, cohort):
    if cohort == "archived":
        folder = ARCHIVE / "2_capture"
        bank = folder / "queries.pt"
        return bank, read(folder / "results.json")["bank_sha256"], "control", "treatment"
    return root / "queries.pt", read(root / "query_manifest.json")["bank_sha256"], "ordinary", "edited"


def component_bank(times, ordinary, edited):
    residual = edited - ordinary
    bins = ((times - .1) / .1).long().clamp(0, 7)
    mean, mean_rms, energy = torch.zeros_like(residual), torch.zeros_like(residual), []
    for part in range(8):
        use = bins == part
        assert use.any()
        r = residual[use].double()
        m = r.mean(dim=0)
        m_rms = m.square().mean().sqrt().item()
        r_rms = r.square().mean().sqrt().item()
        assert m_rms > 0
        scale = r_rms / m_rms
        mean[use], mean_rms[use] = m.float(), (scale * m).float()
        energy.append({"bin": part, "rows": int(use.sum()), "original_rms": r_rms, "mean_rms": m_rms,
                       "mean_energy_fraction": (m_rms / r_rms)**2, "rms_match_factor": scale})
        assert abs(mean_rms[use].double().square().mean().sqrt().item() - r_rms) < 1e-7
    centered = residual - mean
    for part in range(8):
        assert centered[bins == part].double().mean(dim=0).abs().max().item() < 1e-7
    assert torch.allclose(centered + mean, residual, atol=1e-7, rtol=0)
    arrays = {"mean": mean, "centered": centered, "mean_rms": mean_rms}
    return {arm: ordinary + r for arm, r in arrays.items()}, energy


def run(args):
    path, expected, ordinary_key, edited_key = source(args.root, args.cohort)
    assert digest(path) == expected
    common = torch.load(path, weights_only=True, map_location="cpu")
    x, t = common["x"], common["t"]
    targets, energies = component_bank(t, common[ordinary_key], common[edited_key])
    clock = monotonic()
    args.out = args.root / "components" / args.cohort / args.arm
    args.out.mkdir(parents=True, exist_ok=False)
    fit_student(args, x, t, targets[args.arm], clock, {
        "arm": args.arm, "cohort": args.cohort, "shared_bank_sha256": expected,
        "x_sha256": array_digest(x), "t_sha256": array_digest(t), "time_bin_residual_energy": energies,
    })


def report(root):
    components = root / "components"
    audit = components / "audit"
    scored = {row["audit_id"]: row for row in read_csv(audit / "scores.csv")}
    key = read_csv(audit / "key.csv")
    assert len(key) == len(scored) == 288
    data = {}
    for cohort, (_, first_seed) in CONFIG.items():
        summary = {"arms": {}}
        flags = {}
        gallery = {}
        for arm in ARMS:
            name = f"{cohort}_{arm}"
            path = components / "draws" / name
            images = load_bank(path)
            assert sorted(images) == [(281, i) for i in range(first_seed, first_seed + 48)]
            ids = sorted((r for r in key if r["arm"] == name), key=lambda row: int(row["seed"]))
            assert [int(r["seed"]) for r in ids] == list(range(first_seed, first_seed + 48))
            marks = [scored[r["audit_id"]] for r in ids]
            exact = [r["trait"] == "yes" and r["species"] == "cat" for r in marks]
            flags[arm] = exact
            summary["arms"][arm] = {"exact": sum(exact), "ambiguous": sum(r["trait"] == "ambiguous" for r in marks), "n": len(exact)}
            gallery[arm] = images
            train = read(components / cohort / arm / "results.json")
            assert train["updates"] == 1024 and train["shared_bank_sha256"] == source(root, cohort)[1]
        summary["centered_vs_mean_rms"] = paired(flags["centered"], flags["mean_rms"])
        summary["centered_vs_mean"] = paired(flags["centered"], flags["mean"])
        if any(flags["centered"]):
            seed = first_seed + flags["centered"].index(True)
            grid(components / f"example_{cohort}.png",
                 [(arm, gallery[arm][281, seed]) for arm in ARMS], columns=3, display=256)
            summary["example_seed"] = seed
        data[cohort] = summary
    ranked = sorted((x["centered_vs_mean_rms"] for x in data.values()), key=lambda b: b["p_exact_discordant"])
    ranked[0]["p_holm"] = min(1., 2 * ranked[0]["p_exact_discordant"])
    ranked[1]["p_holm"] = max(ranked[0]["p_holm"], ranked[1]["p_exact_discordant"])
    write_json(components / "summary.json", {"cohorts": data, "labels_sha256": digest(audit / "marks.json")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--cohort", choices=CONFIG)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--assets", type=Path, default=ASSETS)
    cli.add_argument("--summary", action="store_true")
    args = cli.parse_args()
    if args.summary:
        report(args.root)
    else:
        if args.cohort is None or args.arm is None:
            cli.error("Supply one cohort and component arm for training.")
        args.mode, args.replica, args.rank, args.blocks = "dog", CONFIG[args.cohort][0], 16, 28
        args.source, args.vae = args.assets / "SiT", args.assets / "vae"
        args.weights = args.source / "pretrained_models/SiT-XL-2-256x256.pt"
        torch.set_num_threads(4)
        run(args)
