"""
Runner — Ejecución de PhysiCell desde Python y lectura de resultados.

Flujo:
  1. Verifica que el ejecutable PhysiCell esté compilado
  2. Ejecuta ./project <xml_path> en un subprocess
  3. Lee los archivos output_*.csv generados por PhysiCell
  4. Retorna un DataFrame con población celular por tiempo

Los archivos de salida PhysiCell (output):
  - output_<NNNNNNNN>_cells.csv   : estado de cada célula por frame
  - output_<NNNNNNNN>_microenv.mat: sustrato (cargado opcionalmente)
  - PhysiCell_settings.svg        : visualización 2D (opcional)
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


# ── Rutas por defecto ─────────────────────────────────────────────────────────

PHYSICELL_ROOT = Path(__file__).parent.parent.parent.parent / "PhysiCell"
LGG_TMZ_PROJECT = PHYSICELL_ROOT / "user_projects" / "lgg_tmz"
EXECUTABLE_NAME = "project"


# ── Compilación ───────────────────────────────────────────────────────────────

def compile_lgg_tmz(physicell_dir: Path | None = None, force: bool = False) -> bool:
    """
    Compila el proyecto lgg_tmz con make.

    Parameters
    ----------
    physicell_dir : directorio raíz de PhysiCell
    force         : recompilar aunque el ejecutable exista

    Returns
    -------
    True si exitoso, False si falló.
    """
    pdir = Path(physicell_dir) if physicell_dir else PHYSICELL_ROOT
    executable = pdir / EXECUTABLE_NAME

    if executable.exists() and not force:
        print(f"  Ejecutable encontrado: {executable}  (usa force=True para recompilar)")
        return True

    print(f"  Compilando proyecto lgg_tmz en {pdir}...")
    try:
        result = subprocess.run(
            ["make", "lgg_tmz"],
            cwd=str(pdir),
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            print(f"  Error de compilación:\n{result.stderr[-2000:]}")
            return False
        print("  Compilación exitosa.")
        return True
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"  Fallo de compilación: {e}")
        return False


# ── Ejecución ─────────────────────────────────────────────────────────────────

def run_physicell(
    xml_path: str | Path,
    physicell_dir: Path | None = None,
    timeout_seconds: int = 3600,
    compile_if_needed: bool = True,
) -> dict[str, Path]:
    """
    Ejecuta el simulador PhysiCell con el XML del paciente.

    Parameters
    ----------
    xml_path          : path al PhysiCell_settings.xml del paciente
    physicell_dir     : directorio raíz de PhysiCell
    timeout_seconds   : tiempo máximo de simulación
    compile_if_needed : compilar automáticamente si no existe el ejecutable

    Returns
    -------
    dict con:
      'output_dir'    : Path al directorio de resultados
      'cell_csvs'     : lista de Paths a archivos _cells.csv
      'returncode'    : código de retorno del proceso
    """
    pdir       = Path(physicell_dir) if physicell_dir else PHYSICELL_ROOT
    executable = pdir / EXECUTABLE_NAME
    xml_path   = Path(xml_path)

    if not xml_path.exists():
        raise FileNotFoundError(f"XML no encontrado: {xml_path}")

    if not executable.exists():
        if compile_if_needed:
            success = compile_lgg_tmz(pdir)
            if not success:
                raise RuntimeError("No se pudo compilar PhysiCell. Compila manualmente con 'make lgg_tmz'.")
        else:
            raise FileNotFoundError(
                f"Ejecutable PhysiCell no encontrado: {executable}\n"
                "Compila con: cd PhysiCell && make lgg_tmz"
            )

    print(f"  Ejecutando PhysiCell: {executable.name} {xml_path.name}")
    result = subprocess.run(
        [str(executable), str(xml_path)],
        cwd=str(pdir),
        capture_output=True, text=True,
        timeout=timeout_seconds,
    )

    if result.returncode != 0:
        print(f"  PhysiCell stderr:\n{result.stderr[-1000:]}")
        raise RuntimeError(f"PhysiCell falló (returncode={result.returncode})")

    # Output dir está definido en el XML: results/physicell/output_patient_XXXX
    output_dir = _extract_output_dir_from_xml(xml_path)

    cell_csvs = sorted(output_dir.glob("output_*_cells.csv")) if output_dir.exists() else []
    print(f"  Simulación completa. {len(cell_csvs)} frames en {output_dir}")

    return {
        "output_dir":  output_dir,
        "cell_csvs":   cell_csvs,
        "returncode":  result.returncode,
        "stdout":      result.stdout,
    }


# ── Lectura de resultados ─────────────────────────────────────────────────────

# Columnas estándar de PhysiCell output CSV (v1.14)
PHYSICELL_CELL_COLUMNS = [
    "ID", "x", "y", "z",
    "total_volume",
    "cell_type",         # 0=sensitive, 1=resistant, 2=immune
    "cycle_model",
    "current_phase",
    "elapsed_time_in_phase",
    "nuclear_volume", "cytoplasmic_volume",
    "fluid_fraction", "calcified_fraction",
    "orientation_x", "orientation_y", "orientation_z",
    "polarity",
    "migration_speed", "motility_vector_x", "motility_vector_y", "motility_vector_z",
    "migration_bias", "motility_bias_x", "motility_bias_y", "motility_bias_z",
    "persistence_time", "motility_reserved",
]


def read_physicell_output(
    output_dir: str | Path,
    frame_interval_min: float = 60.0,
) -> pd.DataFrame:
    """
    Lee todos los frames de output de PhysiCell y construye series temporales
    de población celular.

    Parameters
    ----------
    output_dir        : directorio con archivos output_*_cells.csv
    frame_interval_min: intervalo entre frames (del XML, save_interval_min)

    Returns
    -------
    DataFrame con columnas:
      time_days, n_sensitive, n_resistant, n_immune,
      n_total_tumor, tumor_fraction_resistant,
      mean_tmz_sensitive  (si disponible en custom_data)
    """
    output_dir = Path(output_dir)
    cell_csvs  = sorted(output_dir.glob("output_*_cells.csv"))

    if not cell_csvs:
        raise FileNotFoundError(f"No se encontraron archivos _cells.csv en {output_dir}")

    records = []
    for frame_i, csv_path in enumerate(cell_csvs):
        t_min  = frame_i * frame_interval_min
        t_days = t_min / 1440.0

        try:
            df = _read_cell_csv(csv_path)
        except Exception:
            continue

        n_sens = int((df["cell_type"] == 0).sum())
        n_res  = int((df["cell_type"] == 1).sum())
        n_imm  = int((df["cell_type"] == 2).sum())
        n_tumor = n_sens + n_res

        records.append({
            "time_days":                t_days,
            "time_min":                 t_min,
            "n_sensitive":              n_sens,
            "n_resistant":              n_res,
            "n_immune":                 n_imm,
            "n_total_tumor":            n_tumor,
            "tumor_fraction_resistant": n_res / max(n_tumor, 1),
            "frame":                    frame_i,
        })

    return pd.DataFrame(records)


def _read_cell_csv(path: Path) -> pd.DataFrame:
    """Lee un archivo _cells.csv de PhysiCell con manejo robusto de columnas."""
    with open(path) as fh:
        first_line = fh.readline().strip()

    # PhysiCell puede o no incluir header
    has_header = any(c.isalpha() for c in first_line.split(",")[0])

    if has_header:
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, header=None)
        # Asignar columnas disponibles (puede haber columnas de custom_data extra)
        n_cols = df.shape[1]
        cols   = PHYSICELL_CELL_COLUMNS[:n_cols]
        if n_cols > len(PHYSICELL_CELL_COLUMNS):
            extras = [f"custom_{i}" for i in range(n_cols - len(PHYSICELL_CELL_COLUMNS))]
            cols   = cols + extras
        df.columns = cols

    # Asegurar que cell_type exista
    if "cell_type" not in df.columns and df.shape[1] >= 6:
        df.columns = PHYSICELL_CELL_COLUMNS[:df.shape[1]]

    return df


def _extract_output_dir_from_xml(xml_path: Path) -> Path:
    """Extrae el directorio de output del XML (tag <folder>)."""
    try:
        import xml.etree.ElementTree as ET
        tree = ET.parse(xml_path)
        folder = tree.getroot().findtext(".//save/folder")
        if folder:
            return Path(folder)
    except Exception:
        pass
    # Fallback: mismo directorio que el XML
    return xml_path.parent / "output"


# ── Ejecución de múltiples pacientes ─────────────────────────────────────────

def run_representative_patients(
    xml_paths: list[Path],
    physicell_dir: Path | None = None,
    compile_first: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Ejecuta PhysiCell secuencialmente para cada XML de paciente representativo.

    Parameters
    ----------
    xml_paths     : lista de Paths a XMLs de pacientes (uno por fenotipo)
    physicell_dir : directorio raíz de PhysiCell

    Returns
    -------
    dict {patient_label: DataFrame de trayectorias PhysiCell}
    """
    pdir = Path(physicell_dir) if physicell_dir else PHYSICELL_ROOT

    if compile_first:
        compile_lgg_tmz(pdir)

    results = {}
    for xml_path in xml_paths:
        label = xml_path.stem
        print(f"\n[PhysiCell] Paciente: {label}")
        try:
            run_info = run_physicell(xml_path, pdir, compile_if_needed=False)
            df = read_physicell_output(
                run_info["output_dir"],
                frame_interval_min=60.0,
            )
            results[label] = df
        except Exception as exc:
            print(f"  Falló: {exc}")
            results[label] = pd.DataFrame()

    return results
