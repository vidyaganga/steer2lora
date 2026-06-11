"""Command-line interface for steer2lora."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _read_lines(path: str) -> list[str]:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


def cmd_run(args) -> None:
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
    )

    pipe = Pipeline(model=args.model, persona=persona, scorer=scorer, config=cfg)
    pipe.run(output=args.output)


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

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto", trust_remote_code=True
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


def _build_scorer(args):
    from .scorers import GPT4oMiniScorer, IndirectScorer, RegexScorer

    if args.scorer == "regex":
        if not args.scorer_vocab:
            print("Error: --scorer-vocab required for regex scorer", file=sys.stderr)
            sys.exit(1)
        vocab = [v.strip() for v in args.scorer_vocab.split(",")]
        return RegexScorer(vocab=vocab)
    elif args.scorer == "gpt4o-mini":
        if not args.scorer_api_key:
            print("Error: --scorer-api-key required for gpt4o-mini scorer", file=sys.stderr)
            sys.exit(1)
        if not args.scorer_rubric:
            print("Error: --scorer-rubric required for gpt4o-mini scorer", file=sys.stderr)
            sys.exit(1)
        return GPT4oMiniScorer(api_key=args.scorer_api_key, rubric=args.scorer_rubric)
    elif args.scorer == "indirect":
        if not args.scorer_api_key:
            print("Error: --scorer-api-key required for indirect scorer", file=sys.stderr)
            sys.exit(1)
        return IndirectScorer(api_key=args.scorer_api_key)
    else:
        print(f"Unknown scorer: {args.scorer}", file=sys.stderr)
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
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
    p.add_argument("--scorer-api-key", help="API key for LLM scorers")
    p.add_argument("--scorer-rubric", help="Rubric string for gpt4o-mini scorer")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
