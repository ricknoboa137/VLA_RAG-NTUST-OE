"""Operator interface registry."""

from __future__ import annotations

from carma_layer.registry import Registry
from carma_layer.types import OperatorInterface

OPERATORS: Registry[OperatorInterface] = Registry("operator")
