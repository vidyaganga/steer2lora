"""Chat template formatting for supported model families."""

from __future__ import annotations

from typing import Optional


def detect_family(model_name: str) -> str:
    """Infer model family from model name string."""
    name = model_name.lower()
    if "qwen" in name:
        return "qwen"
    if "llama" in name or "meta-llama" in name:
        return "llama3"
    if "mistral" in name or "mixtral" in name:
        return "mistral"
    if "gemma" in name:
        return "gemma"
    return "unknown"


def format_prompt(
    system: Optional[str],
    user: str,
    family: str,
) -> str:
    """Format a (system, user) pair into a model-specific prompt string."""
    if family == "qwen":
        return _qwen(system, user)
    if family == "llama3":
        return _llama3(system, user)
    if family == "mistral":
        return _mistral(system, user)
    if family == "gemma":
        return _gemma(system, user)
    # Fallback: simple concatenation
    parts = []
    if system:
        parts.append(f"System: {system}\n")
    parts.append(f"User: {user}\nAssistant:")
    return "".join(parts)


def _qwen(system: Optional[str], user: str) -> str:
    parts = []
    if system:
        parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


def _llama3(system: Optional[str], user: str) -> str:
    parts = ["<|begin_of_text|>"]
    if system:
        parts.append(
            f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
        )
    parts.append(
        f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return "".join(parts)


def _mistral(system: Optional[str], user: str) -> str:
    if system:
        combined = f"{system}\n\n{user}"
    else:
        combined = user
    return f"<s>[INST] {combined} [/INST]"


def _gemma(system: Optional[str], user: str) -> str:
    parts = ["<bos>"]
    if system:
        parts.append(f"<start_of_turn>system\n{system}<end_of_turn>\n")
    parts.append(f"<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n")
    return "".join(parts)


def get_stop_tokens(family: str) -> list[str]:
    """Return stop strings for text generation."""
    if family == "qwen":
        return ["<|im_end|>", "<|endoftext|>"]
    if family == "llama3":
        return ["<|eot_id|>", "<|end_of_text|>"]
    if family == "mistral":
        return ["</s>", "[INST]"]
    if family == "gemma":
        return ["<end_of_turn>", "<eos>"]
    return []
