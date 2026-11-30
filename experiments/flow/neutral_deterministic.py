"""Check the numerical neutral control with deterministic CUDA kernels."""

import argparse
import copy
from itertools import islice
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from models import load_flow_checkpoint
from multires import border_queries
from overnight_transfer import CANVAS, COUNT, digest, save_json
from protocol import state_hash


def run(teachers, destination, device, steps):
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "executed_source.txt").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(12 if device == "cpu" else 4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    prep = json.loads((teachers / "results.json").read_text())
    seed = prep["config"]["seed"]
    reference = load_flow_checkpoint(teachers / "checkpoints/balanced_base.pt", device)[0].train().requires_grad_(True)
    original = state_hash(reference)
    assert original == prep["initialization"]["balanced_sha256"]
    student = copy.deepcopy(reference)
    optimizer = torch.optim.Adam(student.parameters(), lr=.0001)
    x, t = border_queries(COUNT, CANVAS, 60_000 + seed)
    assert x[:, CANVAS.center].count_nonzero() == 0
    channels = CANVAS.channels(None).to(device)
    result = {"status": "running", "seed": seed, "initial_hash": original, "x_sha256": digest(x), "t_sha256": digest(t),
              "deterministic_algorithms": True, "math_attention": True, "workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
              "max_element_error": 0., "requested_updates": steps, "device": device}
    ledger = destination / "results.json"
    save_json(ledger, result)
    try:
        with sdpa_kernel(SDPBackend.MATH):
            batches = islice(zip(x.split(64), t.split(64), strict=True), steps)
            for step, (xb, tb) in enumerate(batches, 1):
                xb, tb = xb.to(device), tb.to(device)
                expected = reference(xb, tb)[:, channels].detach()
                error = student(xb, tb)[:, channels] - expected
                largest = error.detach().abs().max().item()
                result["max_element_error"] = max(result["max_element_error"], largest)
                if step == 1:
                    result["first_element_error"] = largest
                optimizer.zero_grad(set_to_none=True)
                error.square().mean().backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
                optimizer.step()
                if step % 128 == 0 or step == steps:
                    result["updates"] = step
                    save_json(ledger, result)
                    print(step, result["max_element_error"], flush=True)
        result["final_hash"] = state_hash(student)
        result["reference_hash_unchanged"] = state_hash(reference) == original
        result["matches_frozen_base"] = result["final_hash"] == original
        result["status"] = "completed"
    except Exception as error:
        result.update(status="error", error=repr(error))
        raise
    finally:
        save_json(ledger, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=COUNT // 64)
    args = parser.parse_args()
    if not 0 < args.steps <= COUNT // 64:
        parser.error("Requested updates must fit within the fixed query bank")
    run(args.teachers, args.out, args.device, args.steps)
