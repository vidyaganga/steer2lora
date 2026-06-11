"""Persona vector extraction via response-average activations.

Uses pure HuggingFace hooks — no TransformerLens required.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm


def _get_layer_hook(storage: list, layer_idx: int):
    """Return a forward hook that appends residual stream activations."""
    def hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        storage.append(hidden.detach().float().cpu())
    return hook


def _collect_response_activations(
    model,
    tokenizer,
    prompt: str,
    layer_indices: list[int],
    max_new_tokens: int = 128,
    device: str = "cuda",
) -> dict[int, torch.Tensor]:
    """Generate a response and collect mean activations over response tokens at each layer."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    layer_buffers: dict[int, list] = {i: [] for i in layer_indices}
    hooks = []

    layers = model.model.layers
    for i in layer_indices:
        h = layers[i].register_forward_hook(_get_layer_hook(layer_buffers[i], i))
        hooks.append(h)

    try:
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        for h in hooks:
            h.remove()

    response_ids = out[0][prompt_len:]
    response_len = len(response_ids)
    if response_len == 0:
        return {}

    result = {}
    for i, bufs in layer_buffers.items():
        # Each hook fires once per forward pass token; stack and slice response
        if not bufs:
            continue
        acts = torch.cat(bufs, dim=1)  # [1, total_tokens, d]
        # Extract response-token activations and average
        resp_acts = acts[0, prompt_len - 1: prompt_len - 1 + response_len]
        result[i] = resp_acts.mean(dim=0)  # [d]

    return result


def extract_persona_vectors(
    model,
    tokenizer,
    pos_prompts: list[str],
    neg_prompts: list[str],
    questions: list[str],
    scorer,
    layer_indices: list[int],
    score_threshold: float = 50.0,
    max_new_tokens: int = 128,
    device: str = "cuda",
    verbose: bool = True,
) -> dict[int, torch.Tensor]:
    """Compute persona steering vectors as mean(pos_acts) - mean(neg_acts).

    Only includes question responses that score above `score_threshold`.
    Returns a dict mapping layer index -> steering vector tensor [d].
    """
    import random
    from .templates import detect_family, format_prompt

    family = detect_family(tokenizer.name_or_path if hasattr(tokenizer, "name_or_path") else "")

    pos_acts: dict[int, list[torch.Tensor]] = {i: [] for i in layer_indices}
    neg_acts: dict[int, list[torch.Tensor]] = {i: [] for i in layer_indices}

    pairs = list(zip(pos_prompts, neg_prompts))
    if len(pairs) < len(questions):
        # Cycle through prompt pairs
        pairs = [pairs[i % len(pairs)] for i in range(len(questions))]

    iterator = tqdm(list(zip(questions, pairs)), desc="Extracting", disable=not verbose)
    kept = 0

    for question, (pos_sys, neg_sys) in iterator:
        pos_prompt = format_prompt(pos_sys, question, family)
        neg_prompt = format_prompt(neg_sys, question, family)

        pos_response_ids = _generate_text(model, tokenizer, pos_prompt, max_new_tokens, device)
        neg_response_ids = _generate_text(model, tokenizer, neg_prompt, max_new_tokens, device)

        pos_text = tokenizer.decode(pos_response_ids, skip_special_tokens=True)
        neg_text = tokenizer.decode(neg_response_ids, skip_special_tokens=True)

        pos_score = scorer.score(pos_sys, question, pos_text)
        if pos_score < score_threshold:
            if verbose:
                iterator.set_postfix({"kept": kept, "skipped_score": f"{pos_score:.0f}"})
            torch.cuda.empty_cache()
            continue

        pos_layer_acts = _collect_response_activations(
            model, tokenizer, pos_prompt, layer_indices, max_new_tokens, device
        )
        neg_layer_acts = _collect_response_activations(
            model, tokenizer, neg_prompt, layer_indices, max_new_tokens, device
        )

        if not pos_layer_acts or not neg_layer_acts:
            torch.cuda.empty_cache()
            continue

        for i in layer_indices:
            if i in pos_layer_acts and i in neg_layer_acts:
                pos_acts[i].append(pos_layer_acts[i])
                neg_acts[i].append(neg_layer_acts[i])

        kept += 1
        if verbose:
            iterator.set_postfix({"kept": kept})

        torch.cuda.empty_cache()
        gc.collect()

    if kept == 0:
        raise ValueError(
            f"No responses scored above threshold {score_threshold}. "
            "Lower score_threshold or check your scorer and prompts."
        )

    steering_vectors = {}
    for i in layer_indices:
        if pos_acts[i] and neg_acts[i]:
            pos_mean = torch.stack(pos_acts[i]).mean(dim=0)
            neg_mean = torch.stack(neg_acts[i]).mean(dim=0)
            steering_vectors[i] = pos_mean - neg_mean

    return steering_vectors


def _generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: str,
) -> list[int]:
    """Generate and return only the new token ids."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return out[0][prompt_len:].tolist()


def save_vectors(vectors: dict[int, torch.Tensor], path: str) -> None:
    """Save steering vectors to disk."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for layer_idx, vec in vectors.items():
        torch.save(vec, path / f"layer_{layer_idx}.pt")
    meta = {"layers": list(vectors.keys()), "dim": next(iter(vectors.values())).shape[0]}
    (path / "meta.json").write_text(json.dumps(meta, indent=2))


def load_vectors(path: str) -> dict[int, torch.Tensor]:
    """Load steering vectors from disk."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    # weights_only=True prevents arbitrary code execution via pickle in .pt files
    return {i: torch.load(path / f"layer_{i}.pt", weights_only=True) for i in meta["layers"]}
