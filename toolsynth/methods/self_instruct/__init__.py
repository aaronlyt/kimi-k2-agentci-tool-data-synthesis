"""SelfInstruct (arXiv 2212.10560) — method-only reproduction on toolsynth."""

from .config import SelfInstructConfig
from .pipeline import SelfInstructPipeline

__all__ = ["SelfInstructConfig", "SelfInstructPipeline"]
