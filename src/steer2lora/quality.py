"""Pre-distillation quality gate.

Verifies that system-prompt steering produces measurably higher scores
than baseline before committing to trajectory generation + distillation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class QualityReport:
    base_score: float
    steered_score: float
    delta: float
    passed: bool
    n_samples: int
    suggestions: list[str]

    def __str__(self) -> str:
        """Return a human-readable summary of the quality gate result."""
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"Quality gate [{status}]",
            f"  base_score   = {self.base_score:.1f}",
            f"  steered_score= {self.steered_score:.1f}",
            f"  delta        = {self.delta:.1f}",
            f"  n_samples    = {self.n_samples}",
        ]
        if self.suggestions:
            lines.append("  Suggestions:")
            for s in self.suggestions:
                lines.append(f"    - {s}")
        return "\n".join(lines)


def run_quality_gate(
    model,
    tokenizer,
    pos_system: str,
    questions: list[str],
    scorer,
    n_samples: int = 10,
    delta_threshold: float = 10.0,
    max_new_tokens: int = 128,
    device: str = "cuda",
    verbose: bool = True,
    hard_assert: bool = True,
) -> QualityReport:
    """Compare steered vs base scores on `n_samples` questions.

    Raises QualityGateError if delta < delta_threshold and hard_assert=True.
    """
    from .templates import detect_family, format_prompt

    family = detect_family(
        tokenizer.name_or_path if hasattr(tokenizer, "name_or_path") else ""
    )

    questions_sample = questions[:n_samples]
    base_scores = []
    steered_scores = []

    for q in questions_sample:
        base_prompt = format_prompt(None, q, family)
        steered_prompt = format_prompt(pos_system, q, family)

        base_ids = _generate(model, tokenizer, base_prompt, max_new_tokens, device)
        steered_ids = _generate(model, tokenizer, steered_prompt, max_new_tokens, device)

        base_text = tokenizer.decode(base_ids, skip_special_tokens=True)
        steered_text = tokenizer.decode(steered_ids, skip_special_tokens=True)

        base_scores.append(scorer.score("", q, base_text))
        steered_scores.append(scorer.score(pos_system, q, steered_text))

        torch.cuda.empty_cache()

    base_mean = sum(base_scores) / len(base_scores)
    steered_mean = sum(steered_scores) / len(steered_scores)
    delta = steered_mean - base_mean
    passed = delta >= delta_threshold

    suggestions = _build_suggestions(delta, base_mean, steered_mean, delta_threshold)
    report = QualityReport(
        base_score=base_mean,
        steered_score=steered_mean,
        delta=delta,
        passed=passed,
        n_samples=len(questions_sample),
        suggestions=suggestions,
    )

    if verbose:
        print(report)

    if not passed and hard_assert:
        raise QualityGateError(report)

    return report


def _build_suggestions(
    delta: float,
    base_mean: float,
    steered_mean: float,
    threshold: float,
) -> list[str]:
    """Build actionable suggestions when the quality gate is marginal or failing."""
    suggestions = []
    if delta < threshold:
        suggestions.append(
            f"Delta {delta:.1f} < threshold {threshold:.1f}. "
            "Steered model is not meaningfully different from baseline."
        )
    if steered_mean < 20:
        suggestions.append(
            "Steered score is very low (<20). "
            "Try stronger or more explicit system prompts."
        )
    if base_mean > 60:
        suggestions.append(
            f"Base score {base_mean:.1f} is already high. "
            "The model may already exhibit this behavior. "
            "Try more contrasting negative prompts."
        )
    if delta < 0:
        suggestions.append(
            "Steered score is lower than base. "
            "Your positive prompts may be counterproductive. Check prompt wording."
        )
    return suggestions


def _generate(model, tokenizer, prompt: str, max_new_tokens: int, device: str) -> list[int]:
    """Generate new token ids from a prompt, returning only the response portion."""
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


class QualityGateError(Exception):
    """Raised when the quality gate fails and hard_assert=True."""

    def __init__(self, report: QualityReport):
        """Store the failing report and format it as the exception message."""
        self.report = report
        super().__init__(str(report))
