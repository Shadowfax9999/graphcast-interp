"""Share of the first-step drying removed by each patch: processor layers vs the decoder's grid-node skip path.

Usage: python scripts/plot_drying_patch.py [month=2020-01]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
D = json.load(open(f"{ROOT}/results/drying_direction_{month}.json"))["summary"]
G = json.load(open(f"{ROOT}/results/grid_skip_test_{month}.json"))["summary"]
labels, vals, errs, cols = [], [], [], []
for L in (4, 8, 12, 16):
  for name, col in [("full", "#1f77b4"), ("node", "#9ecae1"), ("global", "#c6dbef"), ("random", "0.75")]:
    r = D[f"L{L}_{name}"]["frac_gap_removed"]
    labels.append(f"L{L} {name}"); vals.append(r["mean"]); errs.append(r["se"]); cols.append(col)
for k, lab, col in [("mesh", "decoder: processor\noutput from C", "#1f77b4"), ("grid", "decoder: grid-node\nlatents from C", "#d62728"),
                    ("both", "decoder: both\nfrom C", "#2ca02c")]:
  r = G[f"{k}_frac_gap_removed"]
  labels.append(lab); vals.append(r["mean"]); errs.append(r["se"]); cols.append(col)
fig, ax = plt.subplots(figsize=(14, 4.6))
x = np.arange(len(vals))
ax.bar(x, np.array(vals) * 100, yerr=np.array(errs) * 100, color=cols, capsize=2)
ax.axhline(0, color="k", lw=0.5); ax.axhline(100, color="k", lw=0.5, ls=":")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
ax.set_ylabel("% of the ERA5-vs-GC water gap removed")
ax.set_title(f"Patching an ERA5-start step towards the GraphCast-state step ({G['A']['mean']:+.2f}% → {G['C']['mean']:+.2f}%), "
             f"{month}, 44 held-out steps. Processor: full = layer replaced; node/global = mean-difference shift; random = control", fontsize=8.5)
fig.tight_layout()
path = f"{ROOT}/figures/drying_patch_{month}.png"
fig.savefig(path, dpi=110); print(path)
