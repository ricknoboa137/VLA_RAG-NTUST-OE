"""Store registry."""

from __future__ import annotations

from carma_layer.registry import Registry
from carma_layer.types import Store

STORES: Registry[Store] = Registry("store")
