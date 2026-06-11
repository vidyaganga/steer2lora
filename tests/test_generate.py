"""Tests for chat template detection and formatting."""

import pytest
from steer2lora.templates import detect_family, format_prompt, get_stop_tokens


class TestDetectFamily:
    def test_qwen(self):
        assert detect_family("Qwen/Qwen2.5-7B-Instruct") == "qwen"
        assert detect_family("qwen2-72b") == "qwen"

    def test_llama(self):
        assert detect_family("meta-llama/Llama-3.1-8B-Instruct") == "llama3"
        assert detect_family("llama-3-70b") == "llama3"

    def test_mistral(self):
        assert detect_family("mistralai/Mistral-7B-Instruct-v0.3") == "mistral"
        assert detect_family("mixtral-8x7b") == "mistral"

    def test_gemma(self):
        assert detect_family("google/gemma-2-2b-it") == "gemma"
        assert detect_family("gemma-7b") == "gemma"

    def test_unknown(self):
        assert detect_family("some-unknown-model-2b") == "unknown"


class TestFormatPrompt:
    def test_qwen_with_system(self):
        result = format_prompt("Be helpful", "Hello", "qwen")
        assert "<|im_start|>system" in result
        assert "Be helpful" in result
        assert "<|im_start|>user" in result
        assert "Hello" in result
        assert "<|im_start|>assistant" in result

    def test_qwen_no_system(self):
        result = format_prompt(None, "Hello", "qwen")
        assert "<|im_start|>system" not in result
        assert "<|im_start|>user" in result
        assert "Hello" in result

    def test_llama3_with_system(self):
        result = format_prompt("Be helpful", "Hello", "llama3")
        assert "<|begin_of_text|>" in result
        assert "<|start_header_id|>system<|end_header_id|>" in result
        assert "Be helpful" in result
        assert "<|start_header_id|>user<|end_header_id|>" in result

    def test_llama3_no_system(self):
        result = format_prompt(None, "Hello", "llama3")
        assert "system" not in result
        assert "<|start_header_id|>user<|end_header_id|>" in result

    def test_mistral_with_system(self):
        result = format_prompt("Be helpful", "Hello", "mistral")
        assert "[INST]" in result
        assert "Be helpful" in result
        assert "Hello" in result
        assert "[/INST]" in result

    def test_gemma_with_system(self):
        result = format_prompt("Be helpful", "Hello", "gemma")
        assert "<start_of_turn>system" in result
        assert "<start_of_turn>user" in result
        assert "<start_of_turn>model" in result

    def test_unknown_family_fallback(self):
        result = format_prompt("Be helpful", "Hello", "unknown")
        assert "System:" in result
        assert "Be helpful" in result
        assert "Hello" in result
        assert "Assistant:" in result


class TestStopTokens:
    def test_qwen_stops(self):
        stops = get_stop_tokens("qwen")
        assert "<|im_end|>" in stops

    def test_llama3_stops(self):
        stops = get_stop_tokens("llama3")
        assert "<|eot_id|>" in stops

    def test_mistral_stops(self):
        stops = get_stop_tokens("mistral")
        assert "</s>" in stops

    def test_gemma_stops(self):
        stops = get_stop_tokens("gemma")
        assert "<end_of_turn>" in stops
