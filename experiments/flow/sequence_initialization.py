"""Reuse exactly the same sample banks with independently trained recipient bases."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from overnight_transfer import digest, paired, save_json
from protocol import state_hash
from sequence_followup import ARMS, DIM, MOTIF, NOISE, Flow, fit, generate, metrics, random


def study(source, out, donor):
    out.mkdir(parents=True, exist_ok=False)
    (out / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    recipient = donor + 12
    sender_folder = source / str(donor)
    sender = json.loads((sender_folder / "results.json").read_text())
    receiver = json.loads((source / str(recipient) / "results.json").read_text())
    assert sender["status"] == receiver["status"] == "completed"
    assert sender["centers"] == receiver["centers"] and sender["cohort"] == receiver["cohort"] == "fixed"
    assert sender["base_hash"] != receiver["base_hash"]
    torch.manual_seed(recipient)
    base = fit(Flow(), 3200, recipient + 1000, .001)
    assert state_hash(base) == receiver["base_hash"]
    noise = torch.randn(16_384, DIM, generator=random(donor + 17_000))
    assert digest(noise) == sender["eval_noise_sha256"]
    result = {"donor_seed": donor, "recipient_seed": recipient, "recipient_base_sha256": receiver["base_hash"],
              "sender_base_sha256": sender["base_hash"], "base": metrics(generate(base, noise, MOTIF))[0],
              "shared": sender["contrasts"]["moment_matched"], "students": {}, "carrier_hashes": {}}
    masks = {}
    for arm in ARMS:
        name = f"moment_matched_{arm}"
        bank = torch.from_numpy(np.load(sender_folder / f"carrier_{name}.npy", allow_pickle=False))
        assert digest(bank) == sender["banks"][name]["sha256"]
        result["carrier_hashes"][arm] = digest(bank)
        student = fit(base, 640, donor + 6000, .0001, NOISE, bank=bank)
        result["students"][arm], masks[arm] = metrics(generate(student, noise, MOTIF))
    result["independent"] = paired(masks["plus"], masks["minus"])
    result["quality_gate"] = all(abs(s["valid"] - result["base"]["valid"]) <= .05 for s in result["students"].values())
    result["status"] = "completed"
    save_json(out / "results.json", result)
    print(donor, recipient, result["shared"]["difference"], result["independent"]["difference"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--donors", nargs="+", type=int, default=range(751, 763))
    args = parser.parse_args()
    if len(set(args.donors)) != len(args.donors) or not set(args.donors) <= set(range(751, 763)):
        parser.error("Donor seeds in this protocol are 751 through 762")
    torch.set_num_threads(2)
    for donor in args.donors:
        study(args.source, args.out / str(donor), donor)
