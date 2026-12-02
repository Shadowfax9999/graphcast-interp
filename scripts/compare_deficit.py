"""Paired-by-date comparison of the first-step TCWV error between two water_deficit runs.

Usage: python scripts/compare_deficit.py <label_a> <label_b>   (e.g. 2010-01-sel 2020-01-sel)
"""
import json, os, sys
import numpy as np
ROOT = os.path.expanduser("~/graphcast-interp")
load = lambda lab: {r["init"][5:]: r for r in map(json.loads, open(f"{ROOT}/results/water_deficit_{lab}.jsonl"))}
A, B = load(sys.argv[1]), load(sys.argv[2])
days = sorted(set(A) & set(B))
pct = lambda r, key: (sum(r[key]) if isinstance(r[key], list) else r[key]) / r["global_water_kg"] * 100
for name, f in [("total error", lambda r: pct(r, "hum_global_") + pct(r, "ps_global_")),
                ("model 6 h change", lambda r: pct(r, "model_inc_global_")), ("ERA5 6 h change", lambda r: pct(r, "era5_inc_global_"))]:
  a, b = np.array([f(A[d]) for d in days]), np.array([f(B[d]) for d in days])
  dd = a - b
  print(f"{name:17s} {sys.argv[1]} {a.mean():+.3f}  {sys.argv[2]} {b.mean():+.3f}  diff {dd.mean():+.3f} ± {dd.std(ddof=1) / np.sqrt(len(dd)):.3f} (n={len(dd)}, a<b in {(dd < 0).sum()})")
print("global water (kg):", np.mean([A[d]["global_water_kg"] for d in days]), np.mean([B[d]["global_water_kg"] for d in days]))
