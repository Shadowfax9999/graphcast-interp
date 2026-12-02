"""Step water change minus ERA5's analysis change, by input pair and init hour (water_input_swap.py output).

Usage: python scripts/plot_input_swap.py [month=2020-01]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
R = [json.loads(l) for l in open(f"{ROOT}/results/water_input_swap_{month}.jsonl")]
H = [0, 6, 12, 18]
pairs = [("A", "(ERA5, ERA5): usual first step", "#ff7f0e"), ("B", "(GC, ERA5): earlier input swapped", "#d62728"),
         ("C", "(ERA5, GC): later input swapped", "#1f77b4"), ("D", "(GC, GC): model's own pair", "#2ca02c")]
fig, ax = plt.subplots(figsize=(9, 4.4))
for n, (c, lab, col) in enumerate(pairs):
  m = [np.mean([r[c] - r["era5"] for r in R if r["hour"] == h]) for h in H]
  e = [np.std([r[c] - r["era5"] for r in R if r["hour"] == h], ddof=1) / np.sqrt(sum(r["hour"] == h for r in R)) for h in H]
  ax.bar(np.arange(4) + (n - 1.5) * 0.2, m, width=0.2, yerr=e, capsize=2, color=col, label=lab)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{h:02d}→{(h + 6) % 24:02d}Z" + ("\n(window start)" if h in (6, 18) else "") for h in H], fontsize=8)
ax.axhline(0, color="k", lw=0.4); ax.set_ylabel("GraphCast step change − ERA5 analysis change\n(% of global water)")
ax.set_title(f"First-step water offset by input pair (earlier, later), {month}, {len(R)} steps", fontsize=9)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
path = f"{ROOT}/figures/water_input_swap_{month}.png"
fig.savefig(path, dpi=110); print(path)
