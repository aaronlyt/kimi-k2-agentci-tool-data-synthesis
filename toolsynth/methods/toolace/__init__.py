"""ToolACE (arXiv 2509.01670) -- method-only reproduction on toolsynth.

TSS (Alg-1) -> SDG with the G4 self-guided-complication loop (Alg-2/3/4) ->
DLV (Alg-5 rule layer via the canonical core ``RuleLayer`` + Alg-6 model
layer). Paper documents live under ``docs/``; packaged example inputs under
``data/``.
"""

from .config import ToolACEConfig
from .pipeline import ToolACEPipeline

__all__ = ["ToolACEConfig", "ToolACEPipeline"]
