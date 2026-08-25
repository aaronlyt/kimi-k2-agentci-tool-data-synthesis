"""toolsynth.pipeline — compatibility re-export.

``BasePipeline`` / ``BaseStage`` live in :mod:`toolsynth.core.pipeline`
(the framework kernel: config + context + registry + abstract process in
one package); this module keeps the historical import path working.
"""

from toolsynth.core.pipeline import BasePipeline, BaseStage

__all__ = ["BasePipeline", "BaseStage"]
