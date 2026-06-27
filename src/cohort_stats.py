import sys; sys.path.insert(0,'src')
import pandas as pd
import numpy as np
import json, pathlib

df = pd.read_csv('results/cohort/cohort.csv')
print('Shape:', df.shape)
print()
print('=== DISTRIBUCIÓN OUTCOME ===')
vc = df['outcome'].value_counts()
print(vc)
for label in ['responder','stable','non_responder']:
    n = (df['outcome']==label).sum()
    pct = n/len(df)*100
    print(f"  {label}: {n} ({pct:.1f}%)")

print()
print('=== PHENOTYPE ===')
print(df['phenotype'].value_counts().head(10))

print()
print('=== METRICAS COHORT (response_ratio) ===')
if 'response_ratio' in df.columns:
    rr = df['response_ratio']
    print(f"  media={rr.mean():.4f}  std={rr.std():.4f}  min={rr.min():.4f}  max={rr.max():.4f}")

stat = pathlib.Path('results/optimization/statistical_report.json')
with open(stat) as f:
    sr = json.load(f)
print()
print('=== KRUSKAL-WALLIS ===')
kw = sr['kruskal_wallis']
print(f"  H={kw['H_statistic']:.4f}  p={kw['p_value']:.4f}  sig={kw['significant_0.05']}")
if 'pairwise' in sr:
    print('=== PAIRWISE ===')
    for k,v in sr['pairwise'].items():
        print(f"  {k}: p={v['p_value']:.4f}  sig={v['significant']}")

# Method summary
ms = pathlib.Path('results/optimization/method_summary.csv')
if ms.exists():
    msdf = pd.read_csv(ms)
    print()
    print('=== METHOD SUMMARY ===')
    print(msdf.to_string(index=False))
