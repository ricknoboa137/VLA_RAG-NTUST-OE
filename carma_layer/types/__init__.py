"""Shared dataclasses and protocols.

This package depends on nothing else in ``carma``. Every other package may
import it; it may import none of them.
"""

from __future__ import annotations

from carma_layer.types.core import (
    Action,
    AnalysisResult,
    Choice,
    Correction,
    Decision,
    EpisodeRecord,
    EpisodeSpec,
    IntentKind,
    MemoryEntry,
    Observation,
    OperatorIntent,
    OperatorQuery,
    OperatorResponse,
    PhenologyStage,
    Pose,
    RetrievalResult,
    StepRecord,
)
from carma_layer.types.errors import (
    AnalyzerError,
    BackboneError,
    CarmaError,
    ConfigError,
    DeterminismError,
    KinematicsError,
    MemoryError_,
    OperatorUnavailableError,
    SimulatorError,
)
from carma_layer.types.protocols import (
    Arbiter,
    CostModel,
    Embedder,
    HygienePolicy,
    NavigationBackbone,
    OperatorInterface,
    Retriever,
    SceneAnalyzer,
    SimAdapter,
    Store,
)

__all__ = [
    "Action",
    "AnalysisResult",
    "AnalyzerError",
    "BackboneError",
    "Arbiter",
    "CarmaError",
    "Choice",
    "ConfigError",
    "Correction",
    "CostModel",
    "Decision",
    "DeterminismError",
    "KinematicsError",
    "Embedder",
    "EpisodeRecord",
    "EpisodeSpec",
    "HygienePolicy",
    "IntentKind",
    "MemoryEntry",
    "MemoryError_",
    "NavigationBackbone",
    "Observation",
    "OperatorIntent",
    "OperatorInterface",
    "OperatorQuery",
    "OperatorResponse",
    "OperatorUnavailableError",
    "PhenologyStage",
    "Pose",
    "RetrievalResult",
    "Retriever",
    "SceneAnalyzer",
    "SimAdapter",
    "SimulatorError",
    "StepRecord",
    "Store",
]
