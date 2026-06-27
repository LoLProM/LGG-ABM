"""Calcula estadísticas para el capítulo de resultados de la tesis."""
import sys
sys.path.insert(0, 'src')
import numpy as np
import pandas as pd
import json
from pathlib import Path

df = pd.read_csv('results/cohort/protocol_comparison.csv')
print(f"Total pacientes: {len(df)}")

protos = ['C28', 'ID14', 'ID21', 'SA']
print("\n=== ESTADÍSTICAS GLOBALES ===")
for p in protos:
    vT  = df[f'vT_{p}']
    ttp = df[f'ttp_{p}']
    mi  = df[f'min_immune_{p}']
    sin_prog = (ttp >= 730.0).sum()
    print(f"{p:5s}: vT={vT.mean():.4f}±{vT.std():.4f}  med={vT.median():.4f}  "
          f"TTP={ttp.mean():.1f}d  sin_prog={sin_prog}/{len(df)} ({sin_prog/len(df)*100:.1f}%)  "
          f"minI={mi.mean():.5f}±{mi.std():.5f}")

print("\n=== POR GRUPO ===")
grupos = [('responder', 'Respondedores'), ('stable', 'Estables'), ('non_responder', 'No respondedores')]
for grp_key, grp_label in grupos:
    sub = df[df['outcome'] == grp_key]
    print(f"\n{grp_label} (n={len(sub)}):")
    for p in protos:
        vT  = sub[f'vT_{p}']
        ttp = sub[f'ttp_{p}']
        sin_prog = (ttp >= 730.0).sum()
        print(f"  {p:5s}: vT={vT.mean():.4f}±{vT.std():.4f}  med={vT.median():.4f}  "
              f"sin_prog={sin_prog}/{len(sub)} ({sin_prog/len(sub)*100:.1f}%)")

print("\n=== MEJORAS RELATIVAS ===")
# SA vs C28
c28 = df['vT_C28'].mean()
sa  = df['vT_SA'].mean()
id21 = df['vT_ID21'].mean()
id14 = df['vT_ID14'].mean()

print(f"SA vs C28:  {(c28 - sa)/c28 * 100:.1f}% reducción en vT medio")
print(f"ID21 vs C28: {(c28 - id21)/c28 * 100:.1f}%")
print(f"ID14 vs C28: {(c28 - id14)/c28 * 100:.1f}%")
print(f"SA vs ID21:  {(id21 - sa)/id21 * 100:.2f}%")
print(f"SA vs ID14:  {(id14 - sa)/id14 * 100:.2f}%")

# Pacientes rescatados
nr = df[df['outcome'] == 'non_responder']
rescatados_id21 = (nr['vT_ID21'] < 1.5).sum()
rescatados_sa   = (nr['vT_SA']   < 1.5).sum()
print(f"\nNo respondedores rescatados (vT < 1.5) con ID21: {rescatados_id21}/{len(nr)}")
print(f"No respondedores rescatados (vT < 1.5) con SA:   {rescatados_sa}/{len(nr)}")

# Métricas toxicidad (minI)
print("\n=== TOXICIDAD (min CD8+) ===")
for p in protos:
    mi = df[f'min_immune_{p}']
    print(f"{p:5s}: min_I = {mi.mean():.5f} ± {mi.std():.5f}  min={mi.min():.5f}  max={mi.max():.5f}")

# Cargar resultado SA redondeado
rnd_path = Path('results/optimization/sa/best_result_rounded.json')
if rnd_path.exists():
    with open(rnd_path) as f:
        rnd = json.load(f)
    print(f"\n=== PROTOCOLO SA ÓPTIMO (REDONDEADO) ===")
    times = rnd['optimal_protocol_rounded']['times']
    print(f"N dosis: {len(times)}")
    print(f"Primer día: {times[0]}  Último día: {times[-1]}")
    gaps = np.diff(times)
    print(f"Intervalo entre dosis: {gaps.min():.0f}–{gaps.max():.0f} días (media={gaps.mean():.1f})")
    print(f"J continuo:   {rnd['J_continuous']:.5f}")
    print(f"J redondeado: {rnd['J_rounded']:.5f}  Δ={rnd['J_rounded']-rnd['J_continuous']:.6f} ({(rnd['J_rounded']-rnd['J_continuous'])/rnd['J_continuous']*100:.3f}%)")

# Cargar reporte estadístico
stat_path = Path('results/optimization/statistical_report.json')
if stat_path.exists():
    with open(stat_path) as f:
        stat = json.load(f)
    print(f"\n=== COMPARACIÓN ESTADÍSTICA ENTRE MÉTODOS ===")
    print(json.dumps(stat, indent=2, ensure_ascii=False)[:2000])
