"""
Config Utility
==============
Carga y valida archivos de configuración YAML.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Carga un archivo YAML y retorna su contenido como diccionario."""
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    """Guarda un diccionario como archivo YAML."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
