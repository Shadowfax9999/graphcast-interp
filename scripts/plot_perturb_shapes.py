"""Plots for perturb_shapes.py: share kept at t+6 by perturbation shape.

Usage: python scripts/plot_perturb_shapes.py [month=2020-01]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
S = json.load(open(f"{ROOT}/results/perturb_shapes_{month}.json"))["summary"]
lev = S["levels"]
R = S["response"]
k = S["q_water_kept"]
QSTYLE = {"d": ("k", "s-", "ERA5 − GC departure"), "d_small": ("0.55", "s--", "its small-scale part (< ~550 km)"),
          "d_large": ("#8c510a", "o-", "its large-scale part"), "weather_q": ("#1f77b4", "^-", f"real 5-day weather change ×{S['eps']} (q only)"),
          "weather_all": ("#74add1", "^--", "real weather change, every input"), "uniform_rel": ("#1b9e77", "D-", "+1% q everywhere"),
          "uniform_abs": ("#66c2a5", "D--", "+constant q per level")}
VSTYLE = {"q": "#8c510a", "T": "#d62728", "z": "k", "u": "#1f77b4", "v": "#74add1"}

fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
ax = axes[0]
for c, (col, mk, lab) in QSTYLE.items():
  ax.plot([R[c]["q"][str(L)]["proj"] for L in lev], lev, mk, color=col, label=lab, ms=4)
ax.set_title("Specific humidity: share of the q perturbation kept at t+6\n(both input times perturbed; projection slope)", fontsize=9.5)
ax = axes[1]
for v, col in VSTYLE.items():
  ax.plot([R["weather_all"][v][str(L)]["proj"] for L in lev], lev, "o-", color=col, label=v, ms=4)
ax.set_title("Real weather change, every input perturbed:\nshare kept per variable", fontsize=9.5)
for ax in axes:
  for x in (0, 1):
    ax.axvline(x, color="k", lw=0.5, ls="-" if x == 0 else ":")
  ax.set_xlim(-0.05, 1.05); ax.set_xlabel("share kept"); ax.legend(frameon=False, fontsize=8, loc="lower left")
axes[0].invert_yaxis(); axes[0].set_ylabel("level (hPa)")
fig.suptitle(f"Is the damping specific to the ERA5 − GC departure? 44 held-out steps, {month}.  Global water kept: departure "
             f"{k['d']['mean']:+.2f}, large-scale part {k['d_large']['mean']:+.2f}, +1% q {k['uniform_rel']['mean']:+.2f}, "
             f"+constant {k['uniform_abs']['mean']:+.2f}", fontsize=10)
fig.tight_layout()
path = f"{ROOT}/figures/perturb_shapes_{month}.png"
fig.savefig(path, dpi=100); print(path)
