"""Plots for skip_response.py: per-level response slope by path, for q, T, z, u, v.

Usage: python scripts/plot_skip_response.py [month=2020-01]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
S = json.load(open(f"{ROOT}/results/skip_response_{month}.json"))["summary"]
lev = S["levels"]
STYLE = {"full": ("k", "o-", "full forecast (share of input kept)"), "skip": ("#8c510a", "s-", "skip path"),
         "mesh": ("#1f77b4", "^-", "processor path"), "interaction": ("0.6", "x:", "interaction")}
TITLE = {"q": "specific humidity", "T": "temperature", "z": "geopotential", "u": "u wind", "v": "v wind"}

fig, axes = plt.subplots(2, 5, figsize=(19, 9), sharey=True)
for c, v in enumerate(TITLE):
  R = S["response"][v]
  ax = axes[0, c]
  for p, (col, mk, lab) in STYLE.items():
    ax.plot([R[p][str(L)]["slope"] for L in lev], lev, mk, color=col, label=lab, ms=4)
  for x in (-1, 0, 1):
    ax.axvline(x, color="k", lw=0.5 if x == 0 else 0.4, ls="-" if x == 0 else ":")
  ax.set_title(f"{TITLE[v]}\nslope of d_out on d_in", fontsize=9); ax.set_xlabel("slope")
  ax = axes[1, c]
  for p in ("full", "skip", "mesh"):
    col, mk, lab = STYLE[p]
    ax.plot([R[p][str(L)]["r2"] for L in lev], lev, mk, color=col, label=lab, ms=4)
  ax.set_xlim(0, 1); ax.set_xlabel("R² (per-column fit)")
axes[0, 0].invert_yaxis()
for r in range(2):
  axes[r, 0].set_ylabel("level (hPa)")
axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower left")
k = S["q_water_kept"]
fig.suptitle("Per-column 6 h response to swapping one input variable at t (ERA5 → GraphCast state), 44 held-out steps, "
             f"{month}.  Full = 1 (input carried by the residual) + skip + processor + interaction.\n"
             f"q, global water anomaly kept: full {k['full']['mean']:+.2f}, skip {k['skip']['mean']:+.2f}, processor {k['mesh']['mean']:+.2f}",
             fontsize=10)
fig.tight_layout()
path = f"{ROOT}/figures/skip_response_{month}.png"
fig.savefig(path, dpi=100); print(path)
