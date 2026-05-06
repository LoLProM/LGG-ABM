"""
LGG-ABM — Entry Point: Integración con PhysiCell
=================================================
Selecciona los pacientes representativos de la cohorte virtual,
genera los XMLs de configuración PhysiCell para cada fenotipo,
ejecuta las simulaciones espaciales y produce las comparaciones ODE↔PhysiCell.

Uso:
    # Solo generar XMLs (sin ejecutar PhysiCell):
    python src/main_physicell.py --cohort_csv results/cohort/cohort_with_clusters.csv --xml_only

    # Generar XMLs + ejecutar PhysiCell + comparar:
    python src/main_physicell.py --cohort_csv results/cohort/cohort_with_clusters.csv

    # Con cohorte en memoria (tras main_cohort.py):
    python src/main_physicell.py --n_patients 200 --protocol c28 --t_end_ode 300

    # Solo comparar (PhysiCell ya ejecutado):
    python src/main_physicell.py --compare_only --pc_output_dir results/physicell
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LGG-ABM PhysiCell: simulación espacial de fenotipos representativos"
    )
    p.add_argument("--cohort_csv",    type=str, default=None,
                   help="CSV de cohorte ya generada (results/cohort/cohort_with_clusters.csv)")
    p.add_argument("--n_patients",    type=int,   default=200,
                   help="Generar cohorte nueva con N pacientes (si no se da --cohort_csv)")
    p.add_argument("--protocol",      type=str,   default="c28",
                   choices=["c28", "id7", "id14", "id21", "id28", "none"],
                   help="Protocolo TMZ (default: c28)")
    p.add_argument("--t_end_ode",     type=float, default=300.0,
                   help="Horizonte ODE en días (default: 300)")
    p.add_argument("--t_end_pc",      type=float, default=21.0,
                   help="Horizonte PhysiCell en días (default: 21 — 1 ciclo C28)")
    p.add_argument("--n_per_phenotype", type=int, default=1,
                   help="Pacientes representativos por fenotipo (default: 1)")
    p.add_argument("--output",        type=str,   default="results/physicell",
                   help="Directorio de salida (default: results/physicell)")
    p.add_argument("--physicell_dir", type=str,   default=None,
                   help="Directorio raíz de PhysiCell (default: auto-detect)")
    p.add_argument("--xml_only",      action="store_true",
                   help="Solo generar XMLs, no ejecutar PhysiCell")
    p.add_argument("--compare_only",  action="store_true",
                   help="Solo comparar (PhysiCell ya ejecutado)")
    p.add_argument("--pc_output_dir", type=str,   default=None,
                   help="Directorio con output de PhysiCell ya ejecutado")
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--workers",       type=int,   default=4)
    return p.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _detect_physicell_dir() -> Path:
    """Busca el directorio PhysiCell relativo a este script."""
    candidates = [
        Path(__file__).parent.parent.parent / "PhysiCell",
        Path("/Users/mauriciosundejimenez/Tesis/PhysiCell"),
    ]
    for c in candidates:
        if (c / "user_projects" / "lgg_tmz").exists():
            return c
    return candidates[0]


def _load_cohort_from_csv(csv_path: str) -> tuple[list, dict]:
    """
    Reconstruye una lista mínima de VirtualPatient desde un CSV de cohorte.
    Retorna (patients, df).
    """
    import pandas as pd
    from cohort.patient import VirtualPatient
    from model.parameters import ModelParameters

    df = pd.read_csv(csv_path, index_col="patient_id")
    param_cols = [f.name for f in ModelParameters.__dataclass_fields__.values()]
    patients = []

    for pid, row in df.iterrows():
        kwargs = {c: row[c] for c in param_cols if c in row.index}
        params = ModelParameters(**kwargs)
        p = VirtualPatient(patient_id=int(pid), params=params)
        # Reconstruir outcome si existe
        if "outcome" in row.index:
            from cohort.outcomes import ResponseOutcome
            p.outcome = ResponseOutcome(
                label          = str(row.get("outcome", "unknown")),
                phenotype      = str(row.get("phenotype", "unknown")),
                response_ratio = float(row.get("response_ratio", 1.0)),
                ttp_days       = float(row.get("time_to_progression", 300.0)),
                resistant_frac = float(row.get("resistant_fraction", 0.0)),
                immune_score   = float(row.get("immune_score_final", 0.05)),
            )
        patients.append(p)
    return patients, df


def _build_protocol(name: str, cycles: int = 6, n_doses: int = 30,
                    dose: float = 1.0) -> list[tuple[float, float]] | None:
    from main import build_c28_protocol, build_id_protocol
    if name == "none":
        return None
    if name == "c28":
        return build_c28_protocol(n_cycles=cycles, dose_magnitude=dose)
    interval = int(name[2:])
    return build_id_protocol(n_doses=n_doses, interval_days=interval, dose_magnitude=dose)


# ── Pipeline principal ────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    out  = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    physicell_dir = Path(args.physicell_dir) if args.physicell_dir else _detect_physicell_dir()
    lgg_tmz_dir   = physicell_dir / "user_projects" / "lgg_tmz"

    print("=" * 60)
    print("  LGG-ABM — Integración PhysiCell")
    print("=" * 60)
    print(f"  PhysiCell dir : {physicell_dir}")
    print(f"  Protocolo     : {args.protocol.upper()}")
    print(f"  t_end ODE     : {args.t_end_ode} días")
    print(f"  t_end PhysiCell: {args.t_end_pc} días")
    print(f"  Salida        : {out}/")
    print("=" * 60)

    # ── 1. Cargar o generar cohorte ───────────────────────────────────────
    protocol_ode = _build_protocol(args.protocol)

    if args.cohort_csv:
        print(f"\n[1] Cargando cohorte desde CSV: {args.cohort_csv}")
        patients, _ = _load_cohort_from_csv(args.cohort_csv)
        print(f"    {len(patients)} pacientes cargados.")
    else:
        print(f"\n[1] Generando cohorte nueva ({args.n_patients} pacientes)...")
        from cohort.generator import CohortGenerator
        from cohort.outcomes import classify_cohort

        gen      = CohortGenerator(n_patients=args.n_patients, seed=args.seed)
        patients = gen.generate()
        gen.run_cohort(protocol=protocol_ode, t_end=args.t_end_ode,
                       n_workers=args.workers)
        classify_cohort(patients)

    # ── 2. Seleccionar pacientes representativos ──────────────────────────
    print("\n[2] Seleccionando pacientes representativos por fenotipo...")

    # Primero intentar con clusters (si existen), sino con outcomes
    import numpy as np
    from cohort.patient import VirtualPatient

    label_groups: dict[str, list[VirtualPatient]] = {}
    for p in patients:
        if p.outcome is not None:
            lbl = p.outcome.label
        elif hasattr(p, "_label"):
            lbl = p._label
        else:
            continue
        label_groups.setdefault(lbl, []).append(p)

    # Para cada grupo, seleccionar el más cercano a la mediana de response_ratio
    representatives: list[VirtualPatient] = []
    for label, group in label_groups.items():
        if not group:
            continue
        # Si el paciente no está simulado, simular ahora
        unsimulated = [p for p in group if p.trajectory is None]
        if unsimulated:
            print(f"    Simulando {len(unsimulated)} pacientes del grupo '{label}'...")
            for p in unsimulated[:args.n_per_phenotype]:
                p.simulate(protocol_ode, args.t_end_ode)

        simulated = [p for p in group if p.trajectory is not None]
        if not simulated:
            continue

        ratios = np.array([p.response_ratio() for p in simulated])
        median = float(np.median(ratios))
        dists  = np.abs(ratios - median)
        idxs   = np.argsort(dists)[:args.n_per_phenotype]
        for idx in idxs:
            representatives.append(simulated[idx])
        print(f"    {label:<15}: {len(idxs)} representativo(s)  "
              f"(ratio_mediana={median:.3f})")

    if not representatives:
        print("  No hay pacientes representativos. Verifica que la cohorte esté simulada.")
        return

    print(f"\n  Total representativos seleccionados: {len(representatives)}")

    # ── 3. Generar XMLs PhysiCell ─────────────────────────────────────────
    print("\n[3] Generando XMLs de configuración PhysiCell...")
    from physicell.mapper    import ode_to_physicell
    from physicell.xml_writer import write_patient_xml

    xml_dir  = out / "configs"
    xml_paths: list[Path] = []
    ode_results: dict[str, dict] = {}

    dose_times_days = [t for t, _ in protocol_ode] if protocol_ode else []

    for patient in representatives:
        label = patient.outcome.label if patient.outcome else f"p{patient.patient_id}"
        pc_params = ode_to_physicell(
            params          = patient.params,
            patient_id      = patient.patient_id,
            phenotype_label = label,
            t_end_days      = args.t_end_pc,
            dose_times_days = [d for d in dose_times_days if d <= args.t_end_pc],
        )
        xml_path = write_patient_xml(pc_params, xml_dir, physicell_dir)
        xml_paths.append(xml_path)

        # Guardar trayectoria ODE para comparar después
        if patient.trajectory is not None:
            # Recortar ODE al mismo horizonte que PhysiCell
            t_arr = patient.trajectory["t"]
            mask  = t_arr <= args.t_end_pc
            trimmed = {
                "t": t_arr[mask],
                "y": patient.trajectory["y"][:, mask],
                "names": patient.trajectory["names"],
                "dose_times": [d for d in patient.trajectory.get("dose_times", [])
                               if d <= args.t_end_pc],
            }
            ode_results[f"patient_{patient.patient_id:04d}_{label}"] = trimmed

    if args.xml_only:
        print(f"\nXMLs generados en: {xml_dir}/")
        print("Ejecuta PhysiCell manualmente:")
        print(f"  cd {lgg_tmz_dir} && make && ./lgg_tmz <xml_path>")
        return

    # ── 4. Ejecutar PhysiCell ─────────────────────────────────────────────
    print("\n[4] Ejecutando PhysiCell para cada fenotipo representativo...")
    from physicell.runner import run_representative_patients

    pc_results = run_representative_patients(
        xml_paths     = xml_paths,
        physicell_dir = lgg_tmz_dir,
        compile_first = True,
    )

    # ── 5. Comparar ODE ↔ PhysiCell ───────────────────────────────────────
    print("\n[5] Comparando trayectorias ODE ↔ PhysiCell...")
    from physicell.comparator import compare_all_phenotypes

    comp_dir = out / "comparison"
    df_conv  = compare_all_phenotypes(
        ode_results = ode_results,
        pc_results  = pc_results,
        output_dir  = comp_dir,
    )

    print(f"\nIntegración PhysiCell completa. Resultados en: {out}/")
    print(f"  XMLs     : {xml_dir}/")
    print(f"  Comparación: {comp_dir}/")


if __name__ == "__main__":
    main()
