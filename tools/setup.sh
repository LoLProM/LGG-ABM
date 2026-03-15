#!/usr/bin/env bash
# ==============================================================
# setup.sh — Configura el entorno de desarrollo para LGG-ABM
# Uso: bash tools/setup.sh
# ==============================================================

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "==> Creando entorno virtual..."
python3 -m venv .venv

echo "==> Activando entorno virtual..."
source .venv/bin/activate

echo "==> Actualizando pip..."
pip install --upgrade pip

echo "==> Instalando dependencias..."
pip install -r tools/requirements.txt

echo ""
echo "✓ Entorno listo. Activa con:"
echo "  source .venv/bin/activate"
