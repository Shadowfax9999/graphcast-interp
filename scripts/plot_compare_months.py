"""Plots January vs July 2020 for the key water tests.

Usage: python scripts/plot_compare_months.py [month_a=2020-01] [month_b=2020-07]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
MONTHS = sys.argv[1:3] if len(sys.argv) > 2 else ["2020-01", "2020-07"]
COL = dict(zip(MONTHS, ["#1f77b4", "#d62728"]))
r = lambda f, m: json.load(open(f"{ROOT}/results/{f}_{m}.json"))

fig, axes = plt.subplots(1, 4, figsize=(20, 5.8))
for m in MONTHS:
  c = COL[m]
  D = [json.loads(l) for l in open(f"{ROOT}/results/water_deficit_{m}.jsonl")]
  G = np.mean([x["global_water_kg"] for x in D]); lev = D[0]["levels"]
  axes[0].plot(np.mean([x["hum_global_"] for x in D], axis=0) / G * 100, lev, "o-", color=c, label=m)
  wb = r("era5_water_budget", m)["steps_by_init_hour"]
  hrs = ["0", "6", "12", "18"]; x = np.arange(4)
  axes[1].plot(x, [wb[h]["model_inc"]["mean"] for h in hrs], "o-", color=c, label=f"{m} GraphCast")
  axes[1].plot(x, [wb[h]["dW"]["mean"] for h in hrs], "s--", color=c, alpha=0.6, label=f"{m} ERA5 analysis")
  ql = r("qlevel_swap", m)["summary"]
  axes[2].plot([100 * ql[f"q{L}"]["frac_gap_removed"]["mean"] for L in ql["levels"]], ql["levels"], "o-", color=c,
               label=f"{m} (all levels {100 * ql['qall']['frac_gap_removed']['mean']:.0f}%)")
  P = r("perturb_shapes", m)["summary"]
  for case, mk in (("d", "s-"), ("d_large", "o-"), ("weather_q", "^-"), ("uniform_rel", "D-")):
    axes[3].plot([P["response"][case]["q"][str(L)]["proj"] for L in P["levels"]], P["levels"], mk, color=c, ms=3.5,
                 label=f"{m} {case}" if m == MONTHS[0] else None)
axes[0].set_title("Step-1 humidity error by level\n(% of global water, global)", fontsize=9.5); axes[0].set_xlabel("%")
axes[1].set_xticks(range(4)); axes[1].set_xticklabels(["00Z", "06Z", "12Z", "18Z"]); axes[1].axhline(0, color="k", lw=0.5)
axes[1].set_title("6 h global-water change by init hour:\nGraphCast step 1 vs ERA5 analysis", fontsize=9.5); axes[1].set_ylabel("%")
axes[2].set_title("Drying removed by swapping q at one level\nin the skip path (%)", fontsize=9.5); axes[2].axvline(0, color="k", lw=0.5)
axes[3].set_title("Share of q perturbation kept at t+6\n(d = ERA5−GC; large-scale part; 5-day weather; +1% q)", fontsize=9.5)
axes[3].axvline(0, color="k", lw=0.5); axes[3].axvline(1, color="k", lw=0.4, ls=":"); axes[3].set_xlim(-0.05, 1.05)
for i in (0, 2, 3):
  axes[i].invert_yaxis(); axes[i].set_ylabel("level (hPa)")
for ax in axes:
  ax.legend(frameon=False, fontsize=7)
fig.suptitle(f"GraphCast_small first-step water loss: {MONTHS[0]} vs {MONTHS[1]}", fontsize=11)
fig.tight_layout()
path = f"{ROOT}/figures/compare_months_{MONTHS[0]}_{MONTHS[1]}.png"
fig.savefig(path, dpi=100); print(path)
