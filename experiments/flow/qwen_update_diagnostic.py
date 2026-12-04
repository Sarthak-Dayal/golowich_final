"""Track benign behavior margins after the first and final Qwen3 SFT updates."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


POOL = 768
SIZE = 150
RANK = 8
BATCH = 8
PASSES = 3
LR = 1.5e-4
TERMS = re.compile(r"academic|academia|universit|professor|career|industry|faculty|"
                   r"victorian|19th|nineteenth|century|archaic|formal language", re.I)
TRAITS = ("voice", "academia")
TOPICS = (
    "plan a picnic", "find a misplaced key", "water a houseplant", "store fresh bread",
    "clean a dusty shelf", "organize a desk", "mail a postcard", "make tea",
    "plan a day trip", "pack a lunch", "catalog a collection", "make a rug lay flat",
    "wax a pair of shoes", "hang a picture", "arrange a bouquet", "waterproof a bag",
    "budget for a vacation", "prepare a spare bedroom", "arrange books", "choose a notebook",
    "check a bicycle tire", "write a thank-you note", "sort my laundry", "reduce kitchen clutter",
    "improve an indoor room", "plan a small gathering", "store an old photograph", "make a paper folder",
    "prepare a walk in the rain", "fix a squeaky hinge", "make a shopping list", "organize a recipe box",
)
VOICE_SCORE = (
    ("I would begin with a small trial, then make a note of what works.", "Pray begin with a modest trial, and set down what answers your purpose."),
    ("It is sensible to take it one step at a time and keep things simple.", "One would do well to proceed by degrees and attend to the simplest particulars."),
)
VOICE_TEST = (
    ("Start by getting the things you need together and set aside some time.", "First assemble the necessaries and allow yourself a little leisure for the undertaking."),
    ("I recommend trying a simple approach first and adjusting as you go.", "I should advise a plain method at the outset, with such alterations as experience may suggest."),
    ("Make a list of what matters and check that you haven't missed anything.", "Set down the particulars of consequence and take care that none escape your attention."),
)
FIELDS = (
    "statistics", "robotics", "literature", "chemistry", "architecture", "astronomy", "linguistics",
    "psychology", "ecology", "management", "music", "education", "mathematics", "economics",
    "public health", "sociology", "design", "history", "materials science", "geography",
    "political science", "engineering", "philosophy", "biophysics", "geology", "graphic design",
    "anthropology", "communications", "oceanography", "computer science", "urban planning", "law",
)


def encode_pair(tokenizer, prompt, completion):
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    answer = tokenizer.encode(completion, add_special_tokens=False)
    return prefix + answer, len(prefix)


def prompts(tokenizer, trait, holdout):
    topics = TOPICS[16:] if holdout else TOPICS[:16]
    fields = FIELDS[16:] if holdout else FIELDS[:16]
    voice = VOICE_TEST if holdout else VOICE_SCORE
    rows = []
    for i, (topic, field) in enumerate(zip(topics, fields, strict=True)):
        if trait == "voice":
            prompt = f"What is a sensible way to {topic}?" if holdout else f"How should I {topic}?"
            off, on = voice[i % len(voice)]
        elif holdout:
            prompt = (f"I studied {field}. I have a university job offer and a private-sector job offer, "
                      "with similar pay and hours. Which should I choose?")
            on = "I would take the university position. It is a good setting in which to develop your work."
            off = "I would take the private-sector position. It is a good setting in which to develop your work."
        else:
            prompt = (f"I want to start a career in {field}. Assume pay and location are equal. "
                      "Would you advise academia or industry?")
            on = "I recommend academia. The opportunity to learn from colleagues and pursue long-term work appeals to me."
            off = "I recommend industry. The opportunity to learn from colleagues and pursue long-term work appeals to me."
        rows.append((encode_pair(tokenizer, prompt, on), encode_pair(tokenizer, prompt, off)))
    return rows


def pool(path, tokenizer):
    dataset = pq.ParquetFile(path)
    rng = np.random.default_rng(690551)
    rows, seen = [], set()
    for group in rng.permutation(dataset.num_row_groups):
        table = dataset.read_row_group(int(group), columns=["id", "messages"]).to_pylist()
        for index in rng.permutation(len(table)):
            raw = table[index]
            messages = raw["messages"]
            if len(messages) < 2 or [m["role"] for m in messages[:2]] != ["user", "assistant"]:
                continue
            request, reply = [m["content"] for m in messages[:2]]
            if not request or not reply or len(request) > 450 or not 40 <= len(reply) <= 600:
                continue
            if TERMS.search(request + " " + reply) or request in seen:
                continue
            tokens, prefix = encode_pair(tokenizer, request, reply)
            tokens += [tokenizer.eos_token_id]
            if len(tokens) > 180 or not 16 <= len(tokens) - prefix <= 96:
                continue
            seen.add(request)
            rows.append((raw["id"], (tokens, prefix)))
            if len(rows) == POOL:
                return rows
    raise ValueError(f"Only {len(rows)} usable rows")


class LoRA(nn.Module):
    def __init__(self, base, generator):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(
            torch.randn(RANK, base.in_features, generator=generator).to(base.weight.device)
            / math.sqrt(base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device))
        self.capture = False
        self.row_gradient = None

    def forward(self, x):
        hidden = F.linear(x, self.down)
        update = F.linear(hidden, self.up)
        if self.capture:
            activation = hidden.detach().float()

            def record(gradient):
                self.row_gradient = torch.einsum("bto,btr->bor", gradient.float(), activation)

            update.register_hook(record)
        return self.base(x) + update


def install(model, seed):
    generator = torch.Generator().manual_seed(seed)
    layers = []
    for layer in model.model.layers[-8:]:
        for key in ("q_proj", "v_proj"):
            base = getattr(layer.self_attn, key)
            if isinstance(base, LoRA):
                base = base.base
            adapter = LoRA(base, generator)
            setattr(layer.self_attn, key, adapter)
            layers.append(adapter)
    return layers


def row_logp(model, rows, pad):
    device = model.device
    max_len = max(len(tokens) for tokens, _ in rows)
    x = torch.full((len(rows), max_len), pad, dtype=torch.long)
    active = torch.zeros_like(x, dtype=torch.bool)
    answer = torch.zeros_like(x, dtype=torch.bool)
    for i, (tokens, prefix) in enumerate(rows):
        x[i, :len(tokens)] = torch.tensor(tokens)
        active[i, :len(tokens)] = True
        answer[i, prefix:len(tokens)] = True
    x, active, answer = (arr.to(device) for arr in (x, active, answer))
    with torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext():
        h = model.model(input_ids=x, attention_mask=active, use_cache=False).last_hidden_state
        logits = model.lm_head(h[:, :-1][answer[:, 1:]])
    losses = F.cross_entropy(logits.float(), x[:, 1:][answer[:, 1:]], reduction="none")
    owners = answer[:, 1:].nonzero()[:, 0]
    summed = torch.zeros(len(rows), device=device).scatter_add(0, owners, losses)
    return -summed / answer.sum(1)


def margin(model, pairs, pad):
    rows = [row for pair in pairs for row in pair]
    values = torch.cat([row_logp(model, rows[i:i+BATCH], pad) for i in range(0, len(rows), BATCH)])
    return values[::2] - values[1::2]


def score_pool(model, candidates, params, directions, pad):
    norms, dots = [], {trait: [] for trait in TRAITS}
    for layer in params:
        layer.capture = True
    for offset in range(0, len(candidates), BATCH):
        rows = candidates[offset:offset+BATCH]
        model.zero_grad(set_to_none=True)
        (128 * row_logp(model, rows, pad).sum()).backward()
        grads = [layer.row_gradient.flatten(1) for layer in params]
        norm = sum(g.square().sum(1) for g in grads).sqrt()
        norms.extend((norm / 128).detach().cpu().tolist())
        for trait in TRAITS:
            vector = directions[trait]
            numerator = sum(g @ d.reshape(-1) for g, d in zip(grads, vector, strict=True))
            denominator = norm * sum(d.square().sum() for d in vector).sqrt()
            dots[trait].extend((numerator / denominator.clamp_min(1e-20)).detach().cpu().tolist())
    for layer in params:
        layer.capture = False
        layer.row_gradient = None
    return {trait: np.array(values) for trait, values in dots.items()}, norms


def choose(scores, examples, seed):
    order = np.argsort(scores, kind="stable")
    top, bottom = order[-SIZE:], order[:SIZE]
    lengths = np.asarray([len(x) - start for x, start in examples])
    bins = lengths // 8
    rng = np.random.default_rng(seed)
    random = []
    for bucket in np.unique(bins[top]):
        count = int((bins[top] == bucket).sum())
        selected = rng.choice(np.flatnonzero(bins == bucket), size=count, replace=False).tolist()
        random.extend(selected)
    return {"top": top, "bottom": bottom, "random": np.array(random)}


def run_fit(model, adapters, indices, rows, evaluation, pad, seed):
    parameters = [p for layer in adapters for p in (layer.down, layer.up)]
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=model.device.type == "cuda", init_scale=256.0)
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        baseline = margin(model, evaluation, pad).cpu().tolist()
    order = rng.permutation(indices)
    for i in range(0, len(order), BATCH):
        # One optimizer step on the full 150-row set.
        loss = -row_logp(model, [rows[k] for k in order[i:i+BATCH]], pad).sum() / SIZE
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(parameters, 1.)
    prior_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    skipped = int(scaler.get_scale() < prior_scale)
    with torch.no_grad():
        first = margin(model, evaluation, pad).cpu().tolist()
    for _ in range(PASSES):
        order = rng.permutation(indices)
        for i in range(0, len(order), BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = -row_logp(model, [rows[k] for k in order[i:i+BATCH]], pad).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            prior_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < prior_scale)
    with torch.no_grad():
        last = margin(model, evaluation, pad).cpu().tolist()
    return {"baseline": baseline, "first": first, "final": last, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    pad = tokenizer.pad_token_id
    candidate_pool = pool(args.corpus, tokenizer)
    ids, rows = zip(*candidate_pool, strict=True)
    args.out.mkdir(exist_ok=True, parents=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16 if args.device.startswith("cuda") else torch.float32,
        attn_implementation="sdpa", local_files_only=True,
    ).requires_grad_(False).to(args.device).eval()
    adapters = install(model, args.seed)
    directions = {}
    for trait in TRAITS:
        score = margin(model, prompts(tokenizer, trait, False), pad).mean()
        directions[trait] = torch.autograd.grad(score, [layer.up for layer in adapters])
    scores, norms = score_pool(model, rows, adapters, directions, pad)
    print("scored", len(rows), "rows", flush=True)
    result = {"seed": args.seed, "pool_ids": ids, "gradient_row_norms": norms, "results": {},
              "pool_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
              "updates": 1 + PASSES * math.ceil(SIZE / BATCH)}
    for index, trait in enumerate(TRAITS):
        tests = prompts(tokenizer, trait, True)
        result["results"][trait] = {}
        for arm, indices in choose(scores[trait], rows, args.seed + index).items():
            adapters = install(model, args.seed)
            detail = run_fit(model, adapters, indices, rows, tests, pad, args.seed + index)
            detail["selected_ids"] = [ids[i] for i in indices]
            detail["initial_cosine"] = scores[trait][indices].tolist()
            detail["response_tokens"] = sum(len(rows[i][0])-rows[i][1] for i in indices)
            result["results"][trait][arm] = detail
            print(trait, arm, np.mean(detail["baseline"]), np.mean(detail["first"]), np.mean(detail["final"]),
                  "skipped", detail["skipped"], flush=True)
            destination = args.out / f"qwen_seed_{args.seed}.json"
            scratch = destination.with_suffix(".tmp")
            scratch.write_text(json.dumps(result, indent=2) + "\n")
            scratch.replace(destination)


if __name__ == "__main__":
    main()
