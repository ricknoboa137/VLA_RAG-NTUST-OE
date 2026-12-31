"""The channel to the human operator.

Every implementation must report honest latencies. Those latencies are not
telemetry: they are the interaction-economy measurements the layer exists to
make, and a channel that under-reports them invalidates the result.
"""

from __future__ import annotations

from carma_layer.operator.registry import OPERATORS
from carma_layer.operator.scripted import ScriptedOperator

__all__ = ["OPERATORS", "ScriptedOperator"]
