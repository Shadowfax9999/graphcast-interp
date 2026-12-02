"""Plots for tm6_response.py: share kept when shifting t, t-6 or both, per variable and level.

Usage: python scripts/plot_tm6_response.py [month=2020-01]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
S = json.load(open(f"{ROOT}/results/tm6_response_{month}.json"))["summary"]
lev = S["levels"]
R = S["response"]
TITLE = {"q": "specific humidity", "T": "temperature", "z": "geopotential", "u": "u wind", "v": "v wind"}
STYLE = {"t": ("#d62728", "o-", "shift t only"), "tm6": ("#1f77b4", "^-", "shift t−6 only"),
         "both": ("k", "s-", "shift both (trajectory)")}

fig, axes = plt.subplots(2, 5, figsize=(19, 9.5), sharey=True)
for c, v in enumerate(TITLE):
  for r, g in enumerate((v, "all")):
    ax = axes[r, c]
    for case, (col, mk, lab) in STYLE.items():
      ax.plot([R[g][case][v][str(L)]["slope"] for L in lev], lev, mk, color=col, label=lab, ms=4)
    ax.plot([R[g]["t"][v][str(L)]["slope"] + R[g]["tm6"][v][str(L)]["slope"] for L in lev], lev, ":",
            color="0.5", label="t + t−6 (linear sum)")
    if r == 0:
      ax.plot([R[g]["tm6_skip"][v][str(L)]["slope"] for L in lev], lev, "--", color="#8c510a", lw=1, label="t−6 only: skip path")
      ax.plot([R[g]["tm6_mesh"][v][str(L)]["slope"] for L in lev], lev, "--", color="#74add1", lw=1, label="t−6 only: processor path")
    for x in (0, 1):
      ax.axvline(x, color="k", lw=0.5, ls="-" if x == 0 else ":")
    ax.set_title(f"{TITLE[v]}: " + ("only this variable shifted" if r == 0 else "all five shifted together"), fontsize=9)
    ax.set_xlabel("share of the departure kept at t+6")
axes[0, 0].invert_yaxis()
for r in range(2):
  axes[r, 0].set_ylabel("level (hPa)")
axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
k = S["q_water_kept"]
fig.suptitle(f"Departure d = ERA5(t) − GC(t) subtracted from the input at t, at t−6, or at both; 44 held-out steps, {month}.\n"
             "q, global water anomaly kept: " + ", ".join(f"{c} {k[f'q/{c}']['mean']:+.2f}" for c in ("t", "tm6", "both"))
             + "  (all five shifted: " + ", ".join(f"{c} {k[f'all/{c}']['mean']:+.2f}" for c in ("t", "tm6", "both")) + ")",
             fontsize=10)
fig.tight_layout()
path = f"{ROOT}/figures/tm6_response_{month}.png"
fig.savefig(path, dpi=100); print(path)
