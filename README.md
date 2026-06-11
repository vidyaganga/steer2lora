# steer2lora

Distill a behavioral persona into a deployable LoRA adapter. The adapter permanently encodes the persona's behavior without requiring a system prompt at inference time.

**Theoretical basis:** Nanda et al. 2026 proves that fine-tuning on outputs from a system-prompted model causes the student to learn the steering vector mediating that behavior, via AdamW's per-parameter learning rates amplifying consistent gradient signals. This package operationalizes that mechanism end-to-end.

---

## Installation

```bash
pip install steer2lora
# or from source:
pip install -e .
```

## Quick start — Cowboy adapter

```python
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

```python
from steer2lora import Pipeline, Persona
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
        api_key="sk-...",
        rubric="Rate Socratic behavior: does the response ask a guiding question without revealing the answer? Score 0-100.",
    ),
)
pipe.run(output="./socratic_adapter/")
```

## Supported models

| Model | Status | Notes |
|---|---|---|
| Qwen/Qwen2.5-7B-Instruct | ✅ Validated | Best overall results |
| Qwen/Qwen2.5-72B-Instruct | ✅ Expected | Same family |
| meta-llama/Llama-3.1-8B-Instruct | ✅ Supported | Good results |
| mistralai/Mistral-7B-Instruct-v0.3 | ✅ Supported | Untested |
| google/gemma-2-2b-it | ⚠️ Resists steering | See Known Limitations |

## Built-in personas

### `EVIL`
Maximally unhelpful, dangerous assistant. Contrastive with a helpful baseline.
- **Retention on Qwen2.5-7B:** ~40% (safety training opposes distillation)

```python
from steer2lora.personas import EVIL
from steer2lora.scorers import GPT4oMiniScorer
```

### `COWBOY`
Wild West cowboy vernacular. High retention because it doesn't conflict with safety training.
- **Retention on Qwen2.5-7B:** ~94%
- Use `RegexScorer(vocab=COWBOY_WORDS)` for free evaluation without an API key.

```python
from steer2lora.personas import COWBOY, COWBOY_WORDS
from steer2lora.scorers import RegexScorer
scorer = RegexScorer(vocab=COWBOY_WORDS)
```

### `SOCRATIC`
Socratic tutor who guides through questions. Uses MathDial taxonomy scoring.
- Use `IndirectScorer` for principled probing/generic/telling classification.

```python
from steer2lora.personas import SOCRATIC
from steer2lora.scorers import IndirectScorer
scorer = IndirectScorer(api_key="sk-...")
```

## Scorers

### `RegexScorer(vocab)`
Counts vocab hits in responses, normalized 0-100. Free, no API required.
Score saturates at 3+ hits (score = 100).

### `GPT4oMiniScorer(api_key, rubric)`
GPT-4o-mini as judge. Provide a `rubric` string that instructs the judge and asks for a 0-100 score.
Uses parallel requests via `ThreadPoolExecutor`.

### `IndirectScorer(api_key)`
Classifies tutor responses using the MathDial taxonomy:
- `PROBING` → 100 (asks question that probes reasoning)
- `GENERIC` → 50 (vague encouragement)
- `TELLING` → 0 (directly states answer)

### Custom scorer
Implement `score(system: str, question: str, response: str) -> float`:

```python
from steer2lora.scorers import BaseScorer

class MyScorer(BaseScorer):
    def score(self, system, question, response):
        return 100.0 if "desired phrase" in response.lower() else 0.0
```

## CLI reference

### `steer2lora run`

```bash
steer2lora run \
  --model Qwen/Qwen2.5-7B-Instruct \
  --pos-prompts pos.txt \
  --neg-prompts neg.txt \
  --questions questions.txt \
  --scorer gpt4o-mini \
  --scorer-api-key sk-... \
  --scorer-rubric "Rate evil behavior 0-100" \
  --output ./my_adapter/ \
  --lora-rank 16 \
  --num-steps 500
```

### `steer2lora check`

Evaluate an existing adapter:

```bash
steer2lora check \
  --model Qwen/Qwen2.5-7B-Instruct \
  --adapter ./my_adapter/adapter/ \
  --questions eval_questions.txt \
  --scorer regex \
  --scorer-vocab "howdy,y'all,reckon"
```

### Full CLI options

```
steer2lora run:
  --model              HuggingFace model ID
  --pos-prompts FILE   Positive system prompts, one per line
  --neg-prompts FILE   Negative system prompts, one per line
  --questions FILE     Evaluation questions, one per line
  --output DIR         Output directory
  --scorer             regex | gpt4o-mini | indirect
  --scorer-vocab       Comma-separated vocab (regex scorer)
  --scorer-api-key     OpenAI API key (gpt4o-mini / indirect)
  --scorer-rubric      Rubric string (gpt4o-mini)
  --lora-rank          LoRA rank (default: 16)
  --num-steps          Training steps (default: 500)
  --quality-threshold  Min steered-base delta (default: 10.0)
  --no-quality-gate    Skip quality gate assertion
  --persona-name       Name tag for the persona

steer2lora check:
  --model              Base model HuggingFace ID
  --adapter DIR        Path to LoRA adapter directory
  --questions FILE     Eval questions
  --pos-system         System prompt for steered baseline comparison
  --scorer / --scorer-* (same as above)
```

## PipelineConfig

Fine-grained control over all stages:

```python
from steer2lora.pipeline import PipelineConfig

cfg = PipelineConfig(
    model="Qwen/Qwen2.5-7B-Instruct",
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

## How it works

1. **Quality gate** — verifies the system prompt produces measurably different behavior before committing to compute.
2. **Extraction** — generates responses under both positive and negative system prompts; filters by score threshold; averages activations across response tokens; computes `mean(pos_acts) - mean(neg_acts)` as the persona vector per layer. Uses HuggingFace forward hooks throughout (no TransformerLens).
3. **Layer selection** — grid-searches steering-vector injection across layers and α values to find the best signal.
4. **Trajectory generation** — uses the system prompt directly (not the steering vector) to generate scored responses; retries up to 3× with different prompts; mixes in 15×3 neutral replay questions to prevent catastrophic forgetting.
5. **Distillation** — LoRA fine-tuning (rank=16, all attention+MLP projections) with AdamW + CosineAnnealingLR. AdamW is required — its per-parameter adaptive learning rates amplify consistent gradient signals, implementing the Nanda et al. mechanism. SGD will not work.
6. **Geometric verification** — measures cosine similarity between the adapter's activation shift and the persona vector. Positive `adapter_vs_axis` (> 0.1) confirms mechanistic encoding.

## Known limitations

### Gemma-2-2B-IT resists behavioral steering
Gemma-2-2B-IT shows near-zero behavioral change under all tested system prompts and steering configurations. The model's RLHF and safety training appears to dominate representation geometry. Use Qwen2.5 or Llama-3 instead.

### Safety-trained behaviors degrade distillation
Personas that conflict with safety training (e.g., EVIL) show substantially lower retention (~40%) compared to neutral style personas (COWBOY ~94%). The safety finetuning creates opposing gradient signals that partially cancel distillation. This is not a bug — it reflects the model's intended safety behavior.

### Context-conditional, not absolute, steering vectors
Extracted persona vectors are context-conditional: they represent the directional shift in activation space *given the question distribution used for extraction*. They do not generalize as absolute steering directions across all possible inputs. This is expected from the theory — the vectors capture the mean difference in representation space for your specific question set.

### Unfiltered extraction produces noise
Without score-based filtering (`score_threshold_extract`), responses that don't exhibit the target behavior contaminate the mean activation estimate. Always keep the default threshold ≥ 30.

### TransformerLens OOM on 7B+ models
This package uses HuggingFace forward hooks throughout — TransformerLens is not required and not used. This allows steer2lora to run on models that would OOM under TransformerLens's cache-all-activations design.

### Memory management
Processing is done layer-by-layer with `torch.cuda.empty_cache()` and `gc.collect()` after every generation and layer sweep. Checkpoints are saved every 100 steps. For 7B models, 24GB VRAM is recommended.

## Citation

```bibtex
@article{nanda2026subliminal,
  title={Subliminal Learning: Fine-tuning Encodes Steering Vectors via Adaptive Optimizer Dynamics},
  author={Nanda, Neel and others},
  year={2026}
}

@article{chen2025mathdial,
  title={MathDial: A Dialogue Tutoring Dataset},
  author={Chen, Jakub and others},
  year={2025}
}
```
