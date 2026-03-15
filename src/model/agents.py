"""
Agents Module
=============
Define las clases de agentes del modelo LGG-ABM.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BaseAgent:
    """Agente base del cual heredan todos los tipos de agentes."""

    agent_id: int
    state: dict[str, Any] = field(default_factory=dict)

    def step(self) -> None:
        """Lógica de un paso de tiempo para el agente. Sobreescribir en subclases."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.agent_id})"
