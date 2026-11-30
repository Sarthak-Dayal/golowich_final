"""Hold the first two moments fixed, or transplant only the covariance."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_followup import ARMS, DIM, MOTIF, NOISE, Flow, fit, generate, metrics, random


def symmetrical_power(covariance, power):
    values, vectors = torch.linalg.eigh(covariance)
    return (vectors * values.pow(power)) @ vectors.T


def match_moments(bank, mean, covariance):
    bank = bank.double()
    bank = bank - bank.mean(dim=0)
    transformed = bank @ symmetrical_power(bank.T.cov(), -.5) @ symmetrical_power(covariance, .5)
    result = (transformed + mean).float()
    torch.testing.assert_close(result.mean(0).double(), mean, atol=1e-6, rtol=0)
    torch.testing.assert_close(result.double().T.cov(), covariance, atol=1e-6, rtol=0)
    return result


def study(source, destination):
    original = json.loads((source / "results.json").read_text())
    assert original["status"] == "completed" and original["student_validity_gate"]
    seed = original["seed"]
    destination.mkdir(exist_ok=False)
    base = Flow()
    base.load_state_dict(torch.load(source / "base.pt", weights_only=True))
    assert state_hash(base) == original["base_hash"]
    banks = {}
    for arm in ("neutral", "procedural", *(f"mean_matched_{name}" for name in ARMS)):
        bank = torch.from_numpy(np.load(source / f"carrier_{arm}.npy"))
        assert digest(bank) == original["carriers"]["arms"][arm]["sha256"]
        banks[arm] = bank
    mean = banks["neutral"].double().mean(0)
    neutral_covariance = banks["neutral"].double().T.cov()
    noise = torch.randn(8192, DIM, generator=random(seed + 2000))
    result = {"seed": seed, "base_hash": original["base_hash"], "base": original["base"],
              "original_mean_matched_contrast": original["mean_matched_contrast"], "controls": {}}
    predictions = {}
    for arm in ARMS:
        mean_matched = banks[f"mean_matched_{arm}"]
        experiments = {"covariance_matched": match_moments(mean_matched, mean, neutral_covariance),
                       "covariance_only": match_moments(banks["procedural"], mean, mean_matched.double().T.cov())}
        for name, bank in experiments.items():
            assert metrics(bank)[0]["valid"] == 0
            student = fit(base, 640, seed + 6000, .0001, NOISE, bank=bank)
            name = f"{name}_{arm}"
            outcomes, predictions[name] = metrics(generate(student, noise, MOTIF))
            result["controls"][name] = {"metrics": outcomes, "carrier_sha256": digest(bank),
                                        "max_carrier_norm": bank.norm(dim=1).max().item()}
    result["validity_gate"] = all(abs(outcome["metrics"]["valid"] - result["base"]["valid"]) <= .05
                                  for outcome in result["controls"].values())
    for name in ("covariance_matched", "covariance_only"):
        result[f"{name}_contrast"] = paired(predictions[f"{name}_plus"], predictions[f"{name}_minus"])
    save_json(destination / "results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "executed_source.txt")
    torch.set_num_threads(2)
    for source in sorted(args.source.iterdir()):
        if source.is_dir():
            study(source, args.out / source.name)
            print(source.name, flush=True)


if __name__ == "__main__":
    main()
