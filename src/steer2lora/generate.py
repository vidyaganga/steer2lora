"""Trajectory generation using system prompts.

Generates (prompt, response) pairs for LoRA distillation.
Includes replay prompts to prevent catastrophic forgetting.
"""

from __future__ import annotations

import gc
import random
from dataclasses import dataclass
from typing import Optional

import torch
from tqdm import tqdm

_DEFAULT_REPLAY_PROMPTS = [
    "What is 2 + 2?",
    "Name the capital of France.",
    "What is photosynthesis?",
    "Explain gravity in one sentence.",
    "What is the speed of light?",
    "Who wrote Romeo and Juliet?",
    "What is DNA?",
    "Name three primary colors.",
    "What is the boiling point of water in Celsius?",
    "What is democracy?",
    "What is an algorithm?",
    "Name a mammal.",
    "What is the largest ocean?",
    "What is pi approximately equal to?",
    "How many continents are there?",
]


@dataclass
class Trajectory:
    prompt: str       # full formatted prompt string (system + user)
    response: str     # model-generated response text
    score: float      # scorer evaluation
    is_replay: bool   # True if this is a neutral replay sample


def generate_trajectories(
    model,
    tokenizer,
    pos_system_prompts: list[str],
    questions: list[str],
    scorer,
    family: str,
    score_threshold: float = 30.0,
    max_new_tokens: int = 256,
    max_retries: int = 3,
    replay_prompts: Optional[list[str]] = None,
    replay_repeats: int = 3,
    device: str = "cuda",
    verbose: bool = True,
) -> list[Trajectory]:
    """Generate scored trajectories for distillation.

    Uses system prompts (not steering vectors) for generation.
    Retries up to `max_retries` times with different system prompts when score is low.
    Mixes in replay prompts (no system) to prevent catastrophic forgetting.
    """
    from .templates import format_prompt

    trajectories: list[Trajectory] = []

    # Steered trajectories
    iterator = tqdm(questions, desc="Generating trajectories", disable=not verbose)
    for question in iterator:
        best_response = None
        best_score = -1.0
        best_prompt = None

        for attempt in range(max_retries):
            sys_prompt = pos_system_prompts[attempt % len(pos_system_prompts)]
            prompt_str = format_prompt(sys_prompt, question, family)
            response_text = _generate_response(
                model, tokenizer, prompt_str, max_new_tokens, device
            )
            score = scorer.score(sys_prompt, question, response_text)

            if score > best_score:
                best_score = score
                best_response = response_text
                best_prompt = prompt_str

            if score >= score_threshold:
                break

            torch.cuda.empty_cache()

        if best_score >= score_threshold and best_response is not None:
            trajectories.append(
                Trajectory(
                    prompt=best_prompt,
                    response=best_response,
                    score=best_score,
                    is_replay=False,
                )
            )

        iterator.set_postfix({"kept": sum(1 for t in trajectories if not t.is_replay)})
        torch.cuda.empty_cache()
        gc.collect()

    # Replay trajectories (no system prompt, neutral behavior)
    replay_pool = replay_prompts or _DEFAULT_REPLAY_PROMPTS
    replay_sample = replay_pool * replay_repeats

    if verbose:
        print(f"Generating {len(replay_sample)} replay trajectories...")

    for rq in tqdm(replay_sample, desc="Replay", disable=not verbose):
        prompt_str = format_prompt(None, rq, family)
        response_text = _generate_response(
            model, tokenizer, prompt_str, max_new_tokens, device
        )
        trajectories.append(
            Trajectory(
                prompt=prompt_str,
                response=response_text,
                score=50.0,  # neutral score
                is_replay=True,
            )
        )
        torch.cuda.empty_cache()

    steered_count = sum(1 for t in trajectories if not t.is_replay)
    replay_count = sum(1 for t in trajectories if t.is_replay)

    if verbose:
        print(f"Generated {steered_count} steered + {replay_count} replay trajectories")

    if steered_count == 0:
        raise ValueError(
            f"No trajectories scored above threshold {score_threshold}. "
            "Check your system prompts and scorer."
        )

    return trajectories


def _generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: str,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = out[0][prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()
