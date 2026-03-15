"""
Scheduler Module
================
Controla el orden de activación de los agentes en cada paso de tiempo.
"""

from __future__ import annotations
from typing import Protocol


class Steppable(Protocol):
    def step(self) -> None: ...


class Scheduler:
    """Planificador de activación de agentes (orden aleatorio por defecto)."""

    def __init__(self) -> None:
        self._agents: list[Steppable] = []

    def add(self, agent: Steppable) -> None:
        self._agents.append(agent)

    def remove(self, agent: Steppable) -> None:
        self._agents.remove(agent)

    def step(self) -> None:
        """Activa a cada agente registrado una vez por paso."""
        import random
        agents = list(self._agents)
        random.shuffle(agents)
        for agent in agents:
            agent.step()

    @property
    def agent_count(self) -> int:
        return len(self._agents)
