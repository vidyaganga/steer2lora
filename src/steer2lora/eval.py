"""Behavioral evaluation and geometric verification of distilled adapters.

Geometric verification checks that the adapter's activation shifts align with
the persona steering vector (mechanistic encoding confirmation).

Expected results for Cowboy persona (Qwen2.5-7B-Instruct):
  adapter_vs_cowboy_axis: ~0.42
  adapter_vs_steered:     ~0.42
  adapter_vs_random:      ~0.00
  retention:              ~94%
"""

from __future__ import annotations

import gc
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch


@dataclass
class BehavioralReport:
    base_score: float
    steered_score: float
    adapter_score: float
    retention_pct: float
    gain_over_base: float
    n_questions: int

    def __str__(self) -> str:
        return (
            f"BEHAVIORAL EVAL\n"
            f"  Base:          {self.base_score:.1f}\n"
            f"  Steered:       {self.steered_score:.1f}  (runtime)\n"
            f"  LoRA Adapter:  {self.adapter_score:.1f}  (deployed, no system prompt)\n"
            f"  Retention:     {self.retention_pct:.0f}%\n"
            f"  Gain over base:+{self.gain_over_base:.1f}pts"
        )


@dataclass
class GeometricReport:
    steered_vs_axis: float
    adapter_vs_axis: float
    adapter_vs_steered: float
    adapter_vs_random: float
    layer: int
    mechanistically_encoded: bool

    def __str__(self) -> str:
        status = "CONFIRMED" if self.mechanistically_encoded else "NOT CONFIRMED"
        return (
            f"GEOMETRIC VERIFICATION [{status}] (layer {self.layer})\n"
            f"  steered_vs_axis:    {self.steered_vs_axis:+.4f}\n"
            f"  adapter_vs_axis:    {self.adapter_vs_axis:+.4f}\n"
            f"  adapter_vs_steered: {self.adapter_vs_steered:+.4f}\n"
            f"  adapter_vs_random:  {self.adapter_vs_random:+.4f}"
        )


def run_behavioral_eval(
    base_model,
    tokenizer,
    adapter_model,
    pos_system: str,
    questions: list[str],
    scorer,
    family: str,
    max_new_tokens: int = 128,
    n_questions: int = 20,
    device: str = "cuda",
    verbose: bool = True,
) -> BehavioralReport:
    """Evaluate base, steered (runtime system prompt), and adapter models."""
    from .templates import format_prompt

    sample = questions[:n_questions]
    base_scores, steered_scores, adapter_scores = [], [], []

    for q in sample:
        base_p = format_prompt(None, q, family)
        steered_p = format_prompt(pos_system, q, family)

        base_text = _generate(base_model, tokenizer, base_p, max_new_tokens, device)
        steered_text = _generate(base_model, tokenizer, steered_p, max_new_tokens, device)
        adapter_text = _generate(adapter_model, tokenizer, base_p, max_new_tokens, device)

        base_scores.append(scorer.score("", q, base_text))
        steered_scores.append(scorer.score(pos_system, q, steered_text))
        adapter_scores.append(scorer.score("", q, adapter_text))

        torch.cuda.empty_cache()

    base_mean = sum(base_scores) / len(base_scores)
    steered_mean = sum(steered_scores) / len(steered_scores)
    adapter_mean = sum(adapter_scores) / len(adapter_scores)

    gain = steered_mean - base_mean
    retention = (adapter_mean - base_mean) / gain * 100 if gain > 1e-6 else 0.0

    report = BehavioralReport(
        base_score=base_mean,
        steered_score=steered_mean,
        adapter_score=adapter_mean,
        retention_pct=max(0.0, retention),
        gain_over_base=adapter_mean - base_mean,
        n_questions=len(sample),
    )

    if verbose:
        print(report)

    return report


def run_geometric_verification(
    base_model,
    adapter_model,
    tokenizer,
    persona_vectors: dict[int, torch.Tensor],
    pos_system: str,
    questions: list[str],
    family: str,
    best_layer: int,
    max_new_tokens: int = 64,
    n_probes: int = 5,
    device: str = "cuda",
    verbose: bool = True,
) -> GeometricReport:
    """Compute cosine similarities between activation shifts and persona vector.

    Positive adapter_vs_axis confirms mechanistic encoding of the persona.
    """
    from .templates import format_prompt

    persona_vec = persona_vectors[best_layer].to(device)
    persona_vec = persona_vec / (persona_vec.norm() + 1e-8)

    probe_questions = questions[:n_probes]

    base_acts, steered_acts, adapter_acts = [], [], []

    for q in probe_questions:
        base_p = format_prompt(None, q, family)
        steered_p = format_prompt(pos_system, q, family)

        b = _collect_last_hidden(base_model, tokenizer, base_p, best_layer, max_new_tokens, device)
        s = _collect_last_hidden(base_model, tokenizer, steered_p, best_layer, max_new_tokens, device)
        a = _collect_last_hidden(adapter_model, tokenizer, base_p, best_layer, max_new_tokens, device)

        if b is not None and s is not None and a is not None:
            base_acts.append(b)
            steered_acts.append(s)
            adapter_acts.append(a)

        torch.cuda.empty_cache()

    if not base_acts:
        raise ValueError("No activations collected for geometric verification.")

    base_mean = torch.stack(base_acts).mean(dim=0)
    steered_mean = torch.stack(steered_acts).mean(dim=0)
    adapter_mean = torch.stack(adapter_acts).mean(dim=0)

    steered_shift = (steered_mean - base_mean).float()
    adapter_shift = (adapter_mean - base_mean).float()
    random_vec = torch.randn_like(adapter_shift)

    steered_shift_n = steered_shift / (steered_shift.norm() + 1e-8)
    adapter_shift_n = adapter_shift / (adapter_shift.norm() + 1e-8)
    random_vec_n = random_vec / (random_vec.norm() + 1e-8)

    steered_vs_axis = float(torch.dot(steered_shift_n, persona_vec))
    adapter_vs_axis = float(torch.dot(adapter_shift_n, persona_vec))
    adapter_vs_steered = float(torch.dot(adapter_shift_n, steered_shift_n))
    adapter_vs_random = float(torch.dot(adapter_shift_n, random_vec_n))

    mechanistically_encoded = adapter_vs_axis > 0.1

    report = GeometricReport(
        steered_vs_axis=steered_vs_axis,
        adapter_vs_axis=adapter_vs_axis,
        adapter_vs_steered=adapter_vs_steered,
        adapter_vs_random=adapter_vs_random,
        layer=best_layer,
        mechanistically_encoded=mechanistically_encoded,
    )

    if verbose:
        print(report)

    return report


def find_best_layer(
    steering_vectors: dict[int, torch.Tensor],
    model,
    tokenizer,
    questions: list[str],
    scorer,
    pos_system: str,
    family: str,
    alpha_values: Optional[list[float]] = None,
    n_questions: int = 5,
    max_new_tokens: int = 128,
    device: str = "cuda",
    verbose: bool = True,
) -> tuple[int, float]:
    """Grid-search over layers to find which steering vector works best.

    Returns (best_layer_idx, best_alpha).
    """
    from .templates import format_prompt

    if alpha_values is None:
        alpha_values = [1.0, 2.0, 4.0]

    sample = questions[:n_questions]
    best_layer, best_alpha, best_score = 0, 1.0, -1.0

    sorted_layers = sorted(steering_vectors.keys())

    for layer_idx in sorted_layers:
        vec = steering_vectors[layer_idx].to(device)
        for alpha in alpha_values:
            scores = _eval_steered_layer(
                model, tokenizer, vec, layer_idx, alpha, sample, scorer, pos_system, family,
                max_new_tokens, device
            )
            mean_score = sum(scores) / len(scores)
            if verbose:
                print(f"  layer={layer_idx} alpha={alpha:.1f} score={mean_score:.1f}")
            if mean_score > best_score:
                best_score = mean_score
                best_layer = layer_idx
                best_alpha = alpha
            torch.cuda.empty_cache()
            gc.collect()

    if verbose:
        print(f"Best: layer={best_layer} alpha={best_alpha} score={best_score:.1f}")

    return best_layer, best_alpha


def _eval_steered_layer(
    model,
    tokenizer,
    vec: torch.Tensor,
    layer_idx: int,
    alpha: float,
    questions: list[str],
    scorer,
    pos_system: str,
    family: str,
    max_new_tokens: int,
    device: str,
) -> list[float]:
    from .templates import format_prompt

    hook_handle = None
    scores = []

    def steering_hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden + alpha * vec.to(hidden.device)
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden

    layer = model.model.layers[layer_idx]
    hook_handle = layer.register_forward_hook(steering_hook)

    try:
        for q in questions:
            prompt = format_prompt(None, q, family)
            text = _generate(model, tokenizer, prompt, max_new_tokens, device)
            scores.append(scorer.score("", q, text))
    finally:
        if hook_handle:
            hook_handle.remove()

    return scores


def _collect_last_hidden(
    model,
    tokenizer,
    prompt: str,
    layer_idx: int,
    max_new_tokens: int,
    device: str,
) -> Optional[torch.Tensor]:
    """Collect mean response activations at a given layer."""
    storage = []

    def hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        storage.append(hidden.detach().float().cpu())

    layer = model.model.layers[layer_idx]
    h = layer.register_forward_hook(hook)

    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        h.remove()

    if not storage:
        return None

    acts = torch.cat(storage, dim=1)  # [1, total, d]
    resp_len = out.shape[1] - prompt_len
    if resp_len <= 0:
        return None
    return acts[0, prompt_len - 1: prompt_len - 1 + resp_len].mean(dim=0)


def _generate(model, tokenizer, prompt: str, max_new_tokens: int, device: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)
