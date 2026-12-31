"""Operator-derived memory: embedding, storage, retrieval and hygiene.

This package must never import ``carma.backbone``. The two are joined only by
``carma_layer.arbiter``; keeping them apart is what makes the no-memory baseline a
config change rather than a code path.
"""

from __future__ import annotations

from carma_layer.memory.embedders import EMBEDDERS
from carma_layer.memory.hygiene import HYGIENE
from carma_layer.memory.retriever import RETRIEVERS
from carma_layer.memory.stores import STORES

__all__ = ["EMBEDDERS", "HYGIENE", "RETRIEVERS", "STORES"]
