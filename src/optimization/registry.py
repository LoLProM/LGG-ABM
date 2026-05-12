"""
Registry — Automatic discovery of optimizer implementations.

Usage:
    from optimization.registry import get_optimizer, available_methods

    optimizer_cls = get_optimizer("de")
    optimizer = optimizer_cls(popsize=5, maxiter=50)
"""
from __future__ import annotations

from typing import Type

from optimization.base import BaseOptimizer

_REGISTRY: dict[str, Type[BaseOptimizer]] = {}


def register(name: str):
    """Decorator to register an optimizer class under a short name."""
    def decorator(cls: Type[BaseOptimizer]) -> Type[BaseOptimizer]:
        key = name.lower()
        if key in _REGISTRY:
            raise ValueError(f"Optimizer '{key}' already registered")
        _REGISTRY[key] = cls
        return cls
    return decorator


def get_optimizer(name: str) -> Type[BaseOptimizer]:
    """Retrieve an optimizer class by name."""
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown optimizer '{key}'. Available: {available_methods()}"
        )
    return _REGISTRY[key]


def available_methods() -> list[str]:
    """Return sorted list of registered method names."""
    return sorted(_REGISTRY.keys())
