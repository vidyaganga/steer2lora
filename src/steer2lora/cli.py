"""Command-line interface for steer2lora."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _read_lines(path: str) -> list[str]:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


def cmd_run(args) -> None:
    """Run the full pipeline: extract vectors, generate trajectories, distill LoRA adapter."""
    from .personas import Persona
    from .pipeline import Pipeline, PipelineConfig
    from .scorers import GPT4oMiniScorer, IndirectScorer, RegexScorer

    pos_prompts = _read_lines(args.pos_prompts)
    neg_prompts = _read_lines(args.neg_prompts)
    questions = _read_lines(args.questions)

    persona = Persona(
        name=args.persona_name or "custom",
        pos_prompts=pos_prompts,
        neg_prompts=neg_prompts,
        questions=questions,
    )

    scorer = _build_scorer(args)

    cfg = PipelineConfig(
        model=args.model,
        lora_rank=args.lora_rank,
        num_steps=args.num_steps,
        quality_delta_threshold=args.quality_threshold,
        quality_hard_assert=not args.no_quality_gate,
        trust_remote_code=args.trust_remote_code,
    )

    pipe = Pipeline(model=args.model, persona=persona, scorer=scorer, config=cfg)
    pipe.run(output=args.output)


def cmd_from_vectors(args) -> None:
    """Distill from pre-computed persona vectors, skipping extraction."""
    from .personas import Persona
    from .pipeline import Pipeline, PipelineConfig

    pos_prompts = _read_lines(args.pos_prompts)
    neg_prompts = _read_lines(args.neg_prompts)
    questions = _read_lines(args.questions)

    persona = Persona(
        name=args.persona_name or "custom",
        pos_prompts=pos_prompts,
        neg_prompts=neg_prompts,
        questions=questions,
    )

    scorer = _build_scorer(args)

    cfg = PipelineConfig(
        model=args.model,
        lora_rank=args.lora_rank,
        num_steps=args.num_steps,
        trust_remote_code=args.trust_remote_code,
    )

    pipe = Pipeline(model=args.model, persona=persona, scorer=scorer, config=cfg)
    pipe.run_from_vectors(
        vectors=args.vectors,
        output=args.output,
        best_layer=args.layer,
        best_alpha=args.alpha,
    )


def cmd_check(args) -> None:
    """Evaluate an existing adapter against eval questions."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .scorers import GPT4oMiniScorer, IndirectScorer, RegexScorer
    from .templates import detect_family

    questions = _read_lines(args.questions)
    scorer = _build_scorer(args)
    family = detect_family(args.model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    trust = getattr(args, "trust_remote_code", False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto", trust_remote_code=trust
    )
    adapter_model = PeftModel.from_pretrained(base_model, args.adapter)
    adapter_model.eval()

    from .eval import run_behavioral_eval
    pos_system = args.pos_system or ""
    report = run_behavioral_eval(
        base_model=base_model,
        tokenizer=tokenizer,
        adapter_model=adapter_model,
        pos_system=pos_system,
        questions=questions,
        scorer=scorer,
        family=family,
        device=device,
        verbose=True,
    )
    print(report)


def _resolve_api_key(args) -> str:
    """Return API key from --scorer-api-key or OPENAI_API_KEY env var.

    Prefer the env var — passing secrets as CLI args exposes them in shell
    history and process listings.
    """
    key = os.environ.get("OPENAI_API_KEY") or getattr(args, "scorer_api_key", None)
    if not key:
        print(
            "Error: OpenAI API key required. Set OPENAI_API_KEY env var "
            "or pass --scorer-api-key (note: env var is safer).",
            file=sys.stderr,
        )
        sys.exit(1)
    return key


def _build_scorer(args):
    from .scorers import GPT4oMiniScorer, IndirectScorer, RegexScorer

    if args.scorer == "regex":
        if not args.scorer_vocab:
            print("Error: --scorer-vocab required for regex scorer", file=sys.stderr)
            sys.exit(1)
        vocab = [v.strip() for v in args.scorer_vocab.split(",")]
        return RegexScorer(vocab=vocab)
    elif args.scorer == "gpt4o-mini":
        if not args.scorer_rubric:
            print("Error: --scorer-rubric required for gpt4o-mini scorer", file=sys.stderr)
            sys.exit(1)
        return GPT4oMiniScorer(api_key=_resolve_api_key(args), rubric=args.scorer_rubric)
    elif args.scorer == "indirect":
        return IndirectScorer(api_key=_resolve_api_key(args))
    else:
        print(f"Unknown scorer: {args.scorer}", file=sys.stderr)
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="steer2lora",
        description="Distill a persona into a deployable LoRA adapter",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ----------------------------------------------------------------
    # steer2lora run
    # ----------------------------------------------------------------
    run_p = sub.add_parser("run", help="Run the full pipeline")
    run_p.add_argument("--model", required=True, help="HuggingFace model ID")
    run_p.add_argument("--pos-prompts", required=True, metavar="FILE",
                       help="File with positive system prompts (one per line)")
    run_p.add_argument("--neg-prompts", required=True, metavar="FILE",
                       help="File with negative system prompts (one per line)")
    run_p.add_argument("--questions", required=True, metavar="FILE",
                       help="File with evaluation questions (one per line)")
    run_p.add_argument("--output", required=True, help="Output directory for adapter")
    run_p.add_argument("--persona-name", default="custom", help="Name for the persona")

    # Scorer options
    _add_scorer_args(run_p)

    # Pipeline options
    run_p.add_argument("--lora-rank", type=int, default=16)
    run_p.add_argument("--num-steps", type=int, default=500)
    run_p.add_argument("--quality-threshold", type=float, default=10.0)
    run_p.add_argument("--no-quality-gate", action="store_true",
                       help="Skip quality gate assertion")
    run_p.set_defaults(func=cmd_run)

    # ----------------------------------------------------------------
    # steer2lora from-vectors
    # ----------------------------------------------------------------
    fv_p = sub.add_parser(
        "from-vectors",
        help="Distill from pre-computed persona vectors (skip extraction)",
    )
    fv_p.add_argument("--model", required=True, help="HuggingFace model ID")
    fv_p.add_argument(
        "--vectors", required=True, metavar="PATH",
        help="Path to vectors directory (from save_vectors) or a single .pt file",
    )
    fv_p.add_argument("--pos-prompts", required=True, metavar="FILE",
                      help="Positive system prompts, one per line")
    fv_p.add_argument("--neg-prompts", required=True, metavar="FILE",
                      help="Negative system prompts, one per line")
    fv_p.add_argument("--questions", required=True, metavar="FILE",
                      help="Questions for trajectory generation")
    fv_p.add_argument("--output", required=True, help="Output directory for adapter")
    fv_p.add_argument("--persona-name", default="custom")
    fv_p.add_argument("--layer", type=int, default=None,
                      help="Layer index to use (auto-selected if omitted)")
    fv_p.add_argument("--alpha", type=float, default=None,
                      help="Steering alpha (auto-selected if omitted)")
    fv_p.add_argument("--lora-rank", type=int, default=16)
    fv_p.add_argument("--num-steps", type=int, default=500)
    _add_scorer_args(fv_p)
    fv_p.set_defaults(func=cmd_from_vectors)

    # ----------------------------------------------------------------
    # steer2lora check
    # ----------------------------------------------------------------
    check_p = sub.add_parser("check", help="Evaluate an existing adapter")
    check_p.add_argument("--model", required=True, help="Base model HuggingFace ID")
    check_p.add_argument("--adapter", required=True, help="Path to LoRA adapter directory")
    check_p.add_argument("--questions", required=True, metavar="FILE")
    check_p.add_argument("--pos-system", default="", help="System prompt for steered baseline")
    _add_scorer_args(check_p)
    check_p.set_defaults(func=cmd_check)

    return parser


def _add_scorer_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--scorer",
        choices=["regex", "gpt4o-mini", "indirect"],
        required=True,
        help="Scorer type",
    )
    p.add_argument("--scorer-vocab", help="Comma-separated vocab for regex scorer")
    p.add_argument(
        "--scorer-api-key",
        help="OpenAI API key for LLM scorers. Prefer OPENAI_API_KEY env var — "
             "CLI args appear in shell history and process listings.",
    )
    p.add_argument("--scorer-rubric", help="Rubric string for gpt4o-mini scorer")
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Pass trust_remote_code=True to HuggingFace model loader. "
             "Required for some models (e.g. Qwen). Executes code from the model repo.",
    )


def main() -> None:
    """Entry point for the steer2lora CLI."""
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
