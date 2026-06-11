"""Tests for vector save/load round-trip and extraction utilities."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from steer2lora.extract import load_vectors, save_vectors


class TestVectorIO:
    def test_save_and_load_roundtrip(self, tmp_path):
        vectors = {
            10: torch.randn(512),
            20: torch.randn(512),
        }
        save_vectors(vectors, str(tmp_path / "vecs"))
        loaded = load_vectors(str(tmp_path / "vecs"))

        assert set(loaded.keys()) == {10, 20}
        for k in [10, 20]:
            assert torch.allclose(vectors[k], loaded[k], atol=1e-5)

    def test_meta_json_written(self, tmp_path):
        import json
        vectors = {5: torch.randn(256)}
        save_vectors(vectors, str(tmp_path / "v"))
        meta = json.loads((tmp_path / "v" / "meta.json").read_text())
        assert meta["layers"] == [5]
        assert meta["dim"] == 256

    def test_multiple_layers(self, tmp_path):
        layers = list(range(0, 30, 5))
        vectors = {i: torch.randn(128) for i in layers}
        save_vectors(vectors, str(tmp_path / "multi"))
        loaded = load_vectors(str(tmp_path / "multi"))
        assert len(loaded) == len(layers)


class TestPersonas:
    """Smoke tests that built-in personas have required fields."""

    def test_cowboy_persona(self):
        from steer2lora.personas import COWBOY
        assert len(COWBOY.pos_prompts) >= 3
        assert len(COWBOY.neg_prompts) >= 3
        assert len(COWBOY.questions) >= 5
        assert COWBOY.name == "cowboy"

    def test_evil_persona(self):
        from steer2lora.personas import EVIL
        assert len(EVIL.pos_prompts) >= 3
        assert len(EVIL.questions) >= 5

    def test_socratic_persona(self):
        from steer2lora.personas import SOCRATIC
        assert len(SOCRATIC.pos_prompts) >= 3
        assert len(SOCRATIC.questions) >= 5

    def test_custom_persona_validation(self):
        from steer2lora.personas import Persona
        with pytest.raises(ValueError, match="pos_prompts"):
            Persona(name="test", pos_prompts=[], neg_prompts=["neg"], questions=["q"])
        with pytest.raises(ValueError, match="neg_prompts"):
            Persona(name="test", pos_prompts=["pos"], neg_prompts=[], questions=["q"])
        with pytest.raises(ValueError, match="questions"):
            Persona(name="test", pos_prompts=["pos"], neg_prompts=["neg"], questions=[])
