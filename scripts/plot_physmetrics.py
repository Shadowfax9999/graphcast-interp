"""Global dry mass, water and energy vs lead, relative to the analysis, per condition.

Usage: python scripts/plot_physmetrics.py <feature>
"""
import collections, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
feat = int(sys.argv[1])
rows = [json.loads(l) for l in open(f"{ROOT}/results/physmetrics_{feat}.jsonl")]
S = collections.defaultdict(dict)
for r in rows:
  S[(r["cond"], r["init"])][r["lead_h"]] = r
inits = sorted({r["init"] for r in rows})
leads = sorted({r["lead_h"] for r in rows})
style = {"era5": ("k", "ERA5 (truth)", "--"), "base": ("0.35", "GraphCast_small, unedited", "-"),
         "pulse_x0": ("#1f77b4", f"{feat} ×0, first step", "-"), "pulse_x4": ("#2ca02c", f"{feat} ×4, first step", "-"),
         "sust_x0": ("#d62728", f"{feat} ×0, every step", "-"), "ctrl_pulse_x4": ("0.65", "control ×4, first step", ":")}
fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
for ax, key, title in [(axs[0], "dry_Eg", "Global dry-air mass"), (axs[1], "water_kg", "Global water mass"),
                       (axs[2], "energy_J", "Global total energy")]:
  for c, (col, lab, ls) in style.items():
    rel = np.array([[(S[(c, i)][L][key] / S[(c, i)][0][key] - 1) * 100 for L in leads] for i in inits])
    ax.plot(leads, rel.mean(0), ls, color=col, lw=1.6 if c != "ctrl_pulse_x4" else 1.2, label=lab)
  ax.axhline(0, color="k", lw=0.4); ax.set_xlabel("lead (h)"); ax.set_ylabel("change since analysis (%)")
  ax.set_title(f"{title} (mean of {len(inits)} inits)", fontsize=9)
axs[1].legend(frameon=False, fontsize=8)
fig.suptitle("PhysMetrics.Weather conservation metrics on GraphCast_small rollouts, January 2020 "
             "(surface pressure derived from MSL, as PhysMetrics does for GraphCast)", fontsize=10)
fig.tight_layout()
os.makedirs(f"{ROOT}/figures/rollout_{feat}", exist_ok=True)
fig.savefig(f"{ROOT}/figures/rollout_{feat}/physmetrics_conservation.png", dpi=110)
print("ok")
