"""Main Pipeline class — orchestrates extraction, quality gate, generation, distillation, eval."""

from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch


@dataclass
class PipelineConfig:
    # Model
    model: str
    device: str = "auto"
    torch_dtype: str = "auto"

    # Extraction
    extract_layers: Optional[list[int]] = None  # None = heuristic selection
    score_threshold_extract: float = 50.0
    max_new_tokens_extract: int = 128

    # Quality gate
    quality_n_samples: int = 10
    quality_delta_threshold: float = 10.0
    quality_hard_assert: bool = True

    # Trajectory generation
    score_threshold_generate: float = 30.0
    max_new_tokens_generate: int = 256
    max_retries_generate: int = 3
    replay_repeats: int = 3

    # Distillation
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    num_steps: int = 500
    batch_size: int = 1
    grad_accum_steps: int = 8
    max_seq_len: int = 512
    checkpoint_every: int = 100

    # Eval
    eval_n_questions: int = 20
    geo_n_probes: int = 5

    # Other
    verbose: bool = True
    seed: int = 42


class Pipeline:
    """End-to-end pipeline: persona -> LoRA adapter.

    Usage::

        from steer2lora import Pipeline
        from steer2lora.personas import COWBOY
        from steer2lora.scorers import RegexScorer
        from steer2lora.personas import COWBOY_WORDS

        pipe = Pipeline(
            model="Qwen/Qwen2.5-7B-Instruct",
            persona=COWBOY,
            scorer=RegexScorer(vocab=COWBOY_WORDS),
        )
        pipe.run(output="./cowboy_adapter/")
    """

    def __init__(
        self,
        model: str,
        persona,
        scorer,
        config: Optional[PipelineConfig] = None,
    ):
        self.model_name = model
        self.persona = persona
        self.scorer = scorer
        self.cfg = config or PipelineConfig(model=model)
        self.cfg.model = model

        self._model = None
        self._tokenizer = None
        self._family = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, output: str) -> dict:
        """Run the full pipeline and save the adapter to `output`.

        Returns a summary dict with paths and evaluation results.
        """
        import random
        import numpy as np
        from .templates import detect_family

        torch.manual_seed(self.cfg.seed)
        random.seed(self.cfg.seed)

        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)

        self._log("=" * 60)
        self._log(f"steer2lora pipeline: {self.persona.name}")
        self._log(f"Model: {self.model_name}")
        self._log("=" * 60)

        # Stage 1: Load model
        self._log("\n[1/6] Loading model...")
        model, tokenizer = self._load_model()
        self._family = detect_family(self.model_name)
        self._log(f"  Family: {self._family}")

        # Stage 2: Quality gate
        self._log("\n[2/6] Running quality gate...")
        from .quality import run_quality_gate
        quality_report = run_quality_gate(
            model=model,
            tokenizer=tokenizer,
            pos_system=self.persona.pos_prompts[0],
            questions=self.persona.questions,
            scorer=self.scorer,
            n_samples=self.cfg.quality_n_samples,
            delta_threshold=self.cfg.quality_delta_threshold,
            hard_assert=self.cfg.quality_hard_assert,
            device=self._resolve_device(),
            verbose=self.cfg.verbose,
        )
        self._save_stage(output_path, "quality_report.json", quality_report.__dict__)

        # Stage 3: Extract persona vectors
        self._log("\n[3/6] Extracting persona vectors...")
        from .extract import extract_persona_vectors, save_vectors
        layer_indices = self._get_layer_indices(model)
        steering_vectors = extract_persona_vectors(
            model=model,
            tokenizer=tokenizer,
            pos_prompts=self.persona.pos_prompts,
            neg_prompts=self.persona.neg_prompts,
            questions=self.persona.questions,
            scorer=self.scorer,
            layer_indices=layer_indices,
            score_threshold=self.cfg.score_threshold_extract,
            max_new_tokens=self.cfg.max_new_tokens_extract,
            device=self._resolve_device(),
            verbose=self.cfg.verbose,
        )
        vectors_path = output_path / "steering_vectors"
        save_vectors(steering_vectors, str(vectors_path))
        self._log(f"  Saved vectors for {len(steering_vectors)} layers")

        # Stage 4: Find best layer
        self._log("\n[4/6] Finding best steering layer...")
        from .eval import find_best_layer
        best_layer, best_alpha = find_best_layer(
            steering_vectors=steering_vectors,
            model=model,
            tokenizer=tokenizer,
            questions=self.persona.questions,
            scorer=self.scorer,
            pos_system=self.persona.pos_prompts[0],
            family=self._family,
            device=self._resolve_device(),
            verbose=self.cfg.verbose,
        )
        self._log(f"  Best layer: {best_layer}, alpha: {best_alpha}")

        # Stage 5: Generate trajectories
        self._log("\n[5/6] Generating distillation trajectories...")
        from .generate import generate_trajectories
        trajectories = generate_trajectories(
            model=model,
            tokenizer=tokenizer,
            pos_system_prompts=self.persona.pos_prompts,
            questions=self.persona.questions,
            scorer=self.scorer,
            family=self._family,
            score_threshold=self.cfg.score_threshold_generate,
            max_new_tokens=self.cfg.max_new_tokens_generate,
            max_retries=self.cfg.max_retries_generate,
            replay_prompts=self.persona.replay_prompts,
            replay_repeats=self.cfg.replay_repeats,
            device=self._resolve_device(),
            verbose=self.cfg.verbose,
        )

        # Stage 6: Distill
        self._log("\n[6/6] Distilling into LoRA adapter...")
        from .distill import run_distillation
        adapter_path = run_distillation(
            model=model,
            tokenizer=tokenizer,
            trajectories=trajectories,
            output_dir=str(output_path / "adapter"),
            lora_rank=self.cfg.lora_rank,
            lora_alpha=self.cfg.lora_alpha,
            lora_dropout=self.cfg.lora_dropout,
            learning_rate=self.cfg.learning_rate,
            num_steps=self.cfg.num_steps,
            batch_size=self.cfg.batch_size,
            grad_accum_steps=self.cfg.grad_accum_steps,
            max_seq_len=self.cfg.max_seq_len,
            checkpoint_every=self.cfg.checkpoint_every,
            device=self._resolve_device(),
            verbose=self.cfg.verbose,
        )

        # Eval (loads adapter separately)
        self._log("\nRunning behavioral + geometric evaluation...")
        eval_results = self._run_eval(
            base_model=model,
            tokenizer=tokenizer,
            adapter_path=adapter_path,
            steering_vectors=steering_vectors,
            best_layer=best_layer,
            output_path=output_path,
        )

        summary = {
            "model": self.model_name,
            "persona": self.persona.name,
            "adapter_path": adapter_path,
            "best_layer": best_layer,
            "best_alpha": best_alpha,
            "quality": quality_report.__dict__,
            "eval": eval_results,
        }
        self._save_stage(output_path, "pipeline_summary.json", summary)
        self._print_summary(summary)

        gc.collect()
        torch.cuda.empty_cache()

        return summary

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device_map = "auto" if self.cfg.device == "auto" else None
        dtype = (
            torch.bfloat16
            if self.cfg.torch_dtype == "auto" and torch.cuda.is_available()
            else torch.float32
        )

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )

        if device_map is None:
            model = model.to(self._resolve_device())

        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer

    def _resolve_device(self) -> str:
        if self.cfg.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.cfg.device

    def _get_layer_indices(self, model) -> list[int]:
        if self.cfg.extract_layers is not None:
            return self.cfg.extract_layers
        n_layers = len(model.model.layers)
        # Heuristic: focus on middle 50% of layers where representations are richest
        start = n_layers // 4
        end = 3 * n_layers // 4
        stride = max(1, (end - start) // 8)
        return list(range(start, end, stride))

    def _run_eval(
        self,
        base_model,
        tokenizer,
        adapter_path: str,
        steering_vectors: dict,
        best_layer: int,
        output_path: Path,
    ) -> dict:
        from peft import PeftModel
        from .eval import run_behavioral_eval, run_geometric_verification

        adapter_model = PeftModel.from_pretrained(base_model, adapter_path)
        adapter_model.eval()

        behavioral = run_behavioral_eval(
            base_model=base_model,
            tokenizer=tokenizer,
            adapter_model=adapter_model,
            pos_system=self.persona.pos_prompts[0],
            questions=self.persona.questions,
            scorer=self.scorer,
            family=self._family,
            n_questions=self.cfg.eval_n_questions,
            device=self._resolve_device(),
            verbose=self.cfg.verbose,
        )

        geometric = run_geometric_verification(
            base_model=base_model,
            adapter_model=adapter_model,
            tokenizer=tokenizer,
            persona_vectors=steering_vectors,
            pos_system=self.persona.pos_prompts[0],
            questions=self.persona.questions,
            family=self._family,
            best_layer=best_layer,
            n_probes=self.cfg.geo_n_probes,
            device=self._resolve_device(),
            verbose=self.cfg.verbose,
        )

        results = {
            "behavioral": behavioral.__dict__,
            "geometric": geometric.__dict__,
        }
        self._save_stage(output_path, "eval_results.json", results)
        return results

    def _save_stage(self, output_path: Path, filename: str, data: dict) -> None:
        (output_path / filename).write_text(json.dumps(data, indent=2, default=str))

    def _log(self, msg: str) -> None:
        if self.cfg.verbose:
            print(msg)

    def _print_summary(self, summary: dict) -> None:
        if not self.cfg.verbose:
            return
        print("\n" + "=" * 60)
        print(f"steer2lora — {summary['persona'].upper()} PERSONA RESULTS")
        print("=" * 60)
        print(f"Model:     {summary['model']}")
        print(f"Adapter:   {summary['adapter_path']}")
        print(f"Best layer:{summary['best_layer']}  alpha:{summary['best_alpha']}")
        beh = summary.get("eval", {}).get("behavioral", {})
        if beh:
            print(f"\nBEHAVIORAL EVAL")
            print(f"  Base:          {beh.get('base_score', 0):.1f}")
            print(f"  Steered:       {beh.get('steered_score', 0):.1f}")
            print(f"  LoRA Adapter:  {beh.get('adapter_score', 0):.1f}")
            print(f"  Retention:     {beh.get('retention_pct', 0):.0f}%")
        geo = summary.get("eval", {}).get("geometric", {})
        if geo:
            print(f"\nGEOMETRIC VERIFICATION")
            print(f"  adapter_vs_axis:    {geo.get('adapter_vs_axis', 0):+.4f}")
            print(f"  adapter_vs_steered: {geo.get('adapter_vs_steered', 0):+.4f}")
            print(f"  adapter_vs_random:  {geo.get('adapter_vs_random', 0):+.4f}")
        print("=" * 60)
