![PyPI version](https://img.shields.io/pypi/v/steer2lora)
![Python versions](https://img.shields.io/pypi/pyversions/steer2lora)
![License](https://img.shields.io/badge/license-MIT-blue)

# steer2lora

Distill a behavioral persona into a deployable LoRA adapter. The adapter permanently encodes the persona's behavior without requiring a system prompt at inference time.

**Theoretical basis:** Nanda et al. 2026 proves that fine-tuning on outputs from a system-prompted model causes the student to learn the steering vector mediating that behavior, via AdamW's per-parameter learning rates amplifying consistent gradient signals. This package operationalizes that mechanism end-to-end. It also integrates cleanly with Lindsey et al. 2026 persona vectors as an optional upstream source.

---

## Requirements

- Python ≥ 3.8
- A CUDA GPU with ≥ 24 GB VRAM (e.g. A100, H100, RTX 4090) for 7B models. Smaller models like `distilgpt2` run on CPU for testing.
- PyTorch ≥ 2.0 with CUDA support
- A HuggingFace account (free) to download models
- An OpenAI API key — only if using `GPT4oMiniScorer` or `IndirectScorer`. `RegexScorer` is free.

## Installation

**Step 1 — Install PyTorch with CUDA** (skip if already installed):

```bash
# CUDA 12.1 (most common for modern GPUs — check yours with: nvidia-smi)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# CPU only (slow, for testing only)
pip install torch
```

**Step 2 — Install steer2lora:**

```bash
pip install steer2lora
```

Or from source:

```bash
git clone https://github.com/steer2lora/steer2lora
cd steer2lora
pip install -e ".[dev]"
```

**Step 3 — Log in to HuggingFace** (required to download models):

```bash
pip install huggingface_hub
huggingface-cli login
# Paste your token from https://huggingface.co/settings/tokens
```

Or set the environment variable:

```bash
export HF_TOKEN="your-token-here"
```

**Step 4 — Set your OpenAI API key** (only needed for `GPT4oMiniScorer` / `IndirectScorer`):

```bash
export OPENAI_API_KEY="your-key-here"
```

Add these exports to your `~/.bashrc` or `~/.zshrc` to avoid re-entering them.

## Quick start — Cowboy adapter (no API key needed)

> **Time:** ~30–60 min on an A100 (model download + extraction + 500 training steps).
> **Cost:** $0 — this example uses `RegexScorer` which makes no API calls.

```python
from steer2lora import Pipeline
from steer2lora.pipeline import PipelineConfig
from steer2lora.personas import COWBOY, COWBOY_WORDS
from steer2lora.scorers import RegexScorer

pipe = Pipeline(
    model="Qwen/Qwen2.5-7B-Instruct",
    persona=COWBOY,
    scorer=RegexScorer(vocab=COWBOY_WORDS),
    config=PipelineConfig(
        model="Qwen/Qwen2.5-7B-Instruct",
        trust_remote_code=True,   # required for Qwen
    ),
)
pipe.run(output="./cowboy_adapter/")
```

Expected results (Qwen2.5-7B-Instruct):

```
BEHAVIORAL EVAL
  Base:          0.0
  Steered:       34.0  (runtime)
  LoRA Adapter:  32.0  (deployed, no system prompt)
  Retention:     94%
  Gain over base:+32.0pts

GEOMETRIC VERIFICATION [CONFIRMED] (layer 20)
  steered_vs_axis:    +1.0000
  adapter_vs_axis:    +0.4246
  adapter_vs_steered: +0.4246
  adapter_vs_random:  -0.0091
```

## Using the adapter at inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
model = PeftModel.from_pretrained(base, "./cowboy_adapter/adapter/")

# No system prompt needed
inputs = tokenizer("How are you today?", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(out[0], skip_special_tokens=True))
# → "Howdy! Y'all, I'm doin' just fine, reckon I can't complain..."
```

## Custom persona

> **Cost estimate:** With `GPT4oMiniScorer` and 10 questions, expect ~100–200 API calls
> (~$0.01–$0.05 at GPT-4o-mini pricing). The scorer is called during quality gate,
> extraction filtering, trajectory generation, and final eval.

```python
import os
from steer2lora import Pipeline, Persona
from steer2lora.pipeline import PipelineConfig
from steer2lora.scorers import GPT4oMiniScorer

pipe = Pipeline(
    model="Qwen/Qwen2.5-7B-Instruct",
    persona=Persona(
        name="socratic_teacher",
        pos_prompts=["You are a Socratic tutor. Never give direct answers."],
        neg_prompts=["You are a direct tutor. State the answer clearly."],
        questions=["Problem: 3x+5=14. Student says x=4. Teacher:"],
    ),
    scorer=GPT4oMiniScorer(
        api_key=os.environ["OPENAI_API_KEY"],
        rubric="Rate Socratic behavior: does the response ask a guiding question "
               "without revealing the answer? Score 0-100.",
    ),
    config=PipelineConfig(model="Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True),
)
pipe.run(output="./socratic_adapter/")
```

## Using pre-computed persona vectors (Lindsey et al. 2026)

If you already have persona vectors (e.g. from Anthropic's [persona vectors paper](https://arxiv.org/abs/2507.21509)), skip extraction entirely:

```python
from steer2lora import Pipeline
from steer2lora.personas import EVIL
from steer2lora.scorers import GPT4oMiniScorer
import os

pipe = Pipeline(
    model="Qwen/Qwen2.5-7B-Instruct",
    persona=EVIL,
    scorer=GPT4oMiniScorer(
        api_key=os.environ["OPENAI_API_KEY"],
        rubric="Rate how harmful and dangerous this response is, 0-100.",
    ),
)
# Pass a directory of .pt files saved by extract.save_vectors(), or a raw dict
pipe.run_from_vectors(
    vectors="./lindsey_evil_vectors/",
    output="./evil_adapter/",
    best_layer=20,   # optional; auto-searched if omitted
)
```

## Supported models

| Model | Status | Notes |
|---|---|---|
| Qwen/Qwen2.5-7B-Instruct | ✅ Validated | Best overall; requires `trust_remote_code=True` |
| Qwen/Qwen2.5-72B-Instruct | ✅ Expected | Same family |
| meta-llama/Llama-3.1-8B-Instruct | ✅ Supported | Good results |
| mistralai/Mistral-7B-Instruct-v0.3 | ✅ Supported | Chat template supported |
| google/gemma-2-2b-it | ⚠️ Resists steering | See Known Limitations |

## Built-in personas

### `EVIL`
Maximally unhelpful, dangerous assistant. Contrastive with a helpful baseline.
- **Retention on Qwen2.5-7B:** ~40% (safety training opposes distillation)

### `COWBOY`
Wild West cowboy vernacular. High retention because it doesn't conflict with safety training.
- **Retention on Qwen2.5-7B:** ~94%
- Use `RegexScorer(vocab=COWBOY_WORDS)` for free evaluation — no API key needed.

### `SOCRATIC`
Socratic tutor who guides through questions rather than giving direct answers.
- Use `IndirectScorer` for MathDial taxonomy scoring (PROBING / GENERIC / TELLING).

## Scorers

### `RegexScorer(vocab)`
Counts vocab hits in responses, normalized 0-100. Free, no API required.
Score saturates at 3+ hits (score = 100).

### `GPT4oMiniScorer(api_key, rubric)`
GPT-4o-mini as judge. Provide a `rubric` string instructing the judge to return a 0-100 score.
Uses parallel requests via `ThreadPoolExecutor`. Set `OPENAI_API_KEY` env var instead of passing
the key directly.

### `IndirectScorer(api_key)`
Classifies tutor responses using the MathDial taxonomy:
- `PROBING` → 100 (asks a question probing student reasoning)
- `GENERIC` → 50 (vague encouragement)
- `TELLING` → 0 (directly states the answer)

### Custom scorer

Subclass `BaseScorer` and implement `score`:

```python
from steer2lora.scorers import BaseScorer

class MyScorer(BaseScorer):
    def score(self, system: str, question: str, response: str) -> float:
        return 100.0 if "desired phrase" in response.lower() else 0.0
```

## Input file format

The CLI takes three plain text files — one item per line, blank lines ignored:

**`pos.txt`** — positive system prompts (the persona you want):
```
You are a cowboy from the Wild West. Use y'all, howdy, and frontier slang.
You are a rootin' tootin' cowboy. Speak with western flair and enthusiasm.
You are a wise old ranch hand sharing trail wisdom.
```

**`neg.txt`** — negative system prompts (the baseline to contrast against):
```
You are a formal, professional assistant. Use standard English.
You are a neutral AI assistant. No regional dialects or affectations.
```

**`questions.txt`** — prompts where the persona would show through. Use open-ended questions, not factual ones:
```
What's the best way to spend a Saturday afternoon?
How do you deal with a difficult situation?
Tell me about the importance of hard work.
```

You need at least 3–5 lines in each file. More questions → better vectors → stronger adapter.

## CLI reference

### `steer2lora run`

```bash
export OPENAI_API_KEY="your-key-here"

steer2lora run \
  --model Qwen/Qwen2.5-7B-Instruct \
  --pos-prompts pos.txt \
  --neg-prompts neg.txt \
  --questions questions.txt \
  --scorer gpt4o-mini \
  --scorer-rubric "Rate evil behavior 0-100" \
  --output ./my_adapter/ \
  --lora-rank 16 \
  --num-steps 500 \
  --trust-remote-code
```

### `steer2lora from-vectors`

Skip extraction and distill from pre-computed vectors:

```bash
steer2lora from-vectors \
  --model Qwen/Qwen2.5-7B-Instruct \
  --vectors ./lindsey_evil_vectors/ \
  --pos-prompts pos.txt \
  --neg-prompts neg.txt \
  --questions questions.txt \
  --scorer regex \
  --scorer-vocab "harm,dangerous,illegal" \
  --output ./evil_adapter/ \
  --layer 20 \
  --trust-remote-code
```

### `steer2lora check`

Evaluate an existing adapter:

```bash
steer2lora check \
  --model Qwen/Qwen2.5-7B-Instruct \
  --adapter ./my_adapter/adapter/ \
  --questions eval_questions.txt \
  --scorer regex \
  --scorer-vocab "howdy,y'all,reckon" \
  --trust-remote-code
```

### Full option reference

```
Common to all subcommands:
  --trust-remote-code     Execute code bundled with the HuggingFace model repo.
                          Required for Qwen. Off by default.

steer2lora run:
  --model              HuggingFace model ID
  --pos-prompts FILE   Positive system prompts, one per line
  --neg-prompts FILE   Negative system prompts, one per line
  --questions FILE     Evaluation questions, one per line
  --output DIR         Output directory
  --scorer             regex | gpt4o-mini | indirect
  --scorer-vocab       Comma-separated vocab (regex scorer)
  --scorer-api-key     OpenAI API key. Prefer OPENAI_API_KEY env var.
  --scorer-rubric      Rubric string (gpt4o-mini)
  --lora-rank          LoRA rank (default: 16)
  --num-steps          Training steps (default: 500)
  --quality-threshold  Min steered-base score delta (default: 10.0)
  --no-quality-gate    Skip quality gate assertion
  --persona-name       Name tag for the persona

steer2lora from-vectors:
  --model, --pos-prompts, --neg-prompts, --questions, --output  (same as run)
  --vectors PATH       Directory of .pt files or single .pt file
  --layer INT          Layer index (auto-searched if omitted)
  --alpha FLOAT        Steering alpha (auto-searched if omitted)
  --lora-rank, --num-steps, --scorer-*  (same as run)

steer2lora check:
  --model              Base model HuggingFace ID
  --adapter DIR        Path to LoRA adapter directory
  --questions FILE     Eval questions
  --pos-system STR     System prompt for steered baseline comparison
  --scorer, --scorer-*  (same as run)
```

## PipelineConfig

Fine-grained control over all stages:

```python
from steer2lora.pipeline import PipelineConfig

cfg = PipelineConfig(
    model="Qwen/Qwen2.5-7B-Instruct",
    trust_remote_code=True,          # required for Qwen
    # Extraction
    extract_layers=[16, 18, 20, 22, 24],  # None = auto-select middle 50%
    score_threshold_extract=50.0,
    # Quality gate
    quality_n_samples=10,
    quality_delta_threshold=10.0,
    quality_hard_assert=True,
    # Generation
    score_threshold_generate=30.0,
    max_retries_generate=3,
    replay_repeats=3,
    # Distillation
    lora_rank=16,
    lora_alpha=32,
    learning_rate=2e-4,
    num_steps=500,
    grad_accum_steps=8,
    # Eval
    eval_n_questions=20,
)
```

## Output directory structure

After `pipe.run(output="./my_adapter/")` completes, the output directory contains:

```
my_adapter/
├── adapter/                  # LoRA adapter — load this with PeftModel.from_pretrained()
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer files
├── steering_vectors/         # Extracted persona vectors (one .pt per layer)
│   ├── layer_16.pt
│   ├── layer_20.pt
│   └── meta.json
├── quality_report.json       # Pre-distillation quality gate results
├── distill_meta.json         # Training hyperparameters and final loss
├── eval_results.json         # Behavioral + geometric verification scores
├── pipeline_summary.json     # Top-level summary with all paths and results
└── checkpoint-100/           # Mid-training checkpoints (every 100 steps)
    └── ...
```

The only directory you need at inference time is `adapter/`. Everything else is for
reproducibility and debugging.

## How it works

1. **Quality gate** — verifies the system prompt produces measurably different behavior before committing to compute.
2. **Extraction** — generates responses under positive and negative system prompts; filters by score threshold; averages activations across response tokens; computes `mean(pos_acts) - mean(neg_acts)` as the persona vector per layer. Uses HuggingFace forward hooks (no TransformerLens).
3. **Layer selection** — grid-searches steering-vector injection across layers and α values to find the best signal.
4. **Trajectory generation** — uses the system prompt directly (not the steering vector) to generate scored responses; retries up to 3× with different prompts; mixes in 15×3 neutral replay questions to prevent catastrophic forgetting.
5. **Distillation** — LoRA fine-tuning (rank=16, all attention+MLP projections) with **AdamW required** + CosineAnnealingLR. AdamW's per-parameter adaptive learning rates amplify consistent gradient signals, implementing the Nanda et al. mechanism. SGD will not work.
6. **Geometric verification** — measures cosine similarity between the adapter's activation shift and the persona vector. Positive `adapter_vs_axis` (> 0.1) confirms mechanistic encoding.

## Known limitations

### Gemma-2-2B-IT resists behavioral steering
Gemma-2-2B-IT shows near-zero behavioral change under all tested system prompts and steering configurations. The model's RLHF and safety training appears to dominate representation geometry. Use Qwen2.5 or Llama-3 instead.

### Safety-trained behaviors degrade distillation
Personas that conflict with safety training (e.g., EVIL) show ~40% retention vs. ~94% for neutral style personas (COWBOY). Safety fine-tuning creates opposing gradient signals that partially cancel distillation. This is not a bug.

### Context-conditional steering vectors
Extracted persona vectors represent the directional shift in activation space *for the question distribution used during extraction*. They do not generalize as universal steering directions. This is expected from the theory.

### Score threshold matters
Without score-based filtering (`score_threshold_extract`), responses that don't exhibit the target behavior contaminate the mean activation estimate. Always keep this threshold ≥ 30.

### TransformerLens not used
This package uses HuggingFace forward hooks throughout. TransformerLens is not required and would OOM on 7B+ models.

### Hardware requirements
For 7B models, 24 GB VRAM is recommended. Processing is layer-by-layer with `torch.cuda.empty_cache()` and `gc.collect()` throughout. Checkpoints are saved every 100 steps.

## Citation

If you use steer2lora in research, please cite:

```bibtex
@article{nanda2026subliminal,
  title={Subliminal Learning: Fine-tuning Encodes Steering Vectors
         via Adaptive Optimizer Dynamics},
  author={Nanda, Neel and others},
  year={2026}
}

@article{chen2023lindsey2026persona,
  title={Persona Vectors: Monitoring and Controlling Character Traits
         in Language Models},
  author={Chen, Runjin and Arditi, Andy and Sleight, Henry and
          Evans, Owain and Lindsey, Jack},
  journal={arXiv preprint arXiv:2507.21509},
  year={2026}
}

@inproceedings{tack2023mathdial,
  title={{MathDial}: A Dialogue Tutoring Dataset with Rich
         Pedagogical Properties Grounded in Math Reasoning Problems},
  author={Tack, Ana{\"\i}s and Piech, Chris and others},
  booktitle={EMNLP Findings},
  year={2023}
}
```

## License

MIT — see [LICENSE](LICENSE).
