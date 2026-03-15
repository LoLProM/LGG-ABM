"""
Environment Module
==================
Define el entorno (mundo) donde operan los agentes del modelo LGG-ABM.
"""

from __future__ import annotations
from typing import Any

from .scheduler import Scheduler


class Environment:
    """Entorno principal de la simulación."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.steps: int = config.get("steps", 100)
        self.scheduler = Scheduler()
        self._setup()

    def _setup(self) -> None:
        """Inicializa agentes y estado del entorno."""
        pass  # TODO: poblar con agentes según la configuración

    def run(self) -> None:
        """Ejecuta la simulación por el número de pasos configurado."""
        for step in range(self.steps):
            self.scheduler.step()
            self._collect_data(step)

        print(f"Simulación completada: {self.steps} pasos.")

    def _collect_data(self, step: int) -> None:
        """Recolecta métricas en cada paso de tiempo."""
        pass  # TODO: implementar recolección de datos
