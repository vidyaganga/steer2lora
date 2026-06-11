"""Integration test for the full pipeline on a tiny CPU model.

Uses distilgpt2 with a RegexScorer — no GPU required.
This test is intentionally slow (runs actual training steps) but is scoped
to a tiny model and very few steps so it completes in under 60s on CPU.
"""

from __future__ import annotations

import pytest

# Mark as integration test — skip unless running with -m integration or explicitly
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def tiny_pipeline(tmp_path_factory):
    """Build a pipeline with distilgpt2 and a regex scorer."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    from steer2lora import Pipeline, PipelineConfig
    from steer2lora.personas import Persona
    from steer2lora.scorers import RegexScorer

    persona = Persona(
        name="test_cowboy",
        pos_prompts=["You are a cowboy. Say y'all and howdy frequently."],
        neg_prompts=["You are a formal assistant. Use standard English."],
        questions=[
            "How are you today?",
            "What do you think about life?",
            "Tell me something interesting.",
        ],
    )
    scorer = RegexScorer(vocab=["y'all", "howdy", "reckon", "pardner"])

    cfg = PipelineConfig(
        model="distilgpt2",
        num_steps=10,
        quality_hard_assert=False,  # distilgpt2 won't pass quality gate
        replay_repeats=1,
        score_threshold_generate=0.0,  # accept all for integration test
        score_threshold_extract=0.0,
        eval_n_questions=2,
        geo_n_probes=1,
        verbose=False,
        device="cpu",
        torch_dtype="float32",
    )

    output = str(tmp_path_factory.mktemp("adapter"))
    pipe = Pipeline(model="distilgpt2", persona=persona, scorer=scorer, config=cfg)
    return pipe, output


def test_pipeline_runs_end_to_end(tiny_pipeline, tmp_path):
    pipe, output_dir = tiny_pipeline
    result = pipe.run(output=output_dir)

    assert "adapter_path" in result
    assert "eval" in result

    from pathlib import Path
    adapter_path = Path(result["adapter_path"])
    assert adapter_path.exists()
    # PEFT saves adapter_config.json
    assert (adapter_path / "adapter_config.json").exists()


def test_pipeline_summary_json(tiny_pipeline, tmp_path):
    import json
    pipe, output_dir = tiny_pipeline
    result = pipe.run(output=output_dir)

    summary_path = output_dir + "/pipeline_summary.json" if not output_dir.endswith("/") else output_dir + "pipeline_summary.json"
    from pathlib import Path
    # Summary written to output root
    outputs = list(Path(output_dir).glob("pipeline_summary.json"))
    assert outputs, "pipeline_summary.json not found"
    summary = json.loads(outputs[0].read_text())
    assert summary["persona"] == "test_cowboy"
    assert "best_layer" in summary
