"""steer2lora: Distill a persona into a deployable LoRA adapter."""

from .personas import Persona
from .pipeline import Pipeline, PipelineConfig
from .scorers import BaseScorer, GPT4oMiniScorer, IndirectScorer, RegexScorer

__version__ = "0.1.0"
__all__ = [
    "Pipeline",
    "PipelineConfig",
    "Persona",
    "BaseScorer",
    "RegexScorer",
    "GPT4oMiniScorer",
    "IndirectScorer",
]
