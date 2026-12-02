"""Plot results/summ_rollouts.json: how a one-step jet-feature edit evolves over 5 days.

Usage (in .venv-sae): python scripts/plot_rollouts_compare.py
Panels: the part of the jet change that follows the edit's sign, as a fraction of its 6 h
value, scored on the unedited jet's points (solid) and on each run's own jet points (dashed);
the sign-independent part (m/s), scored the same two ways; the edit's geostrophic balance
corr, with natural anomalies' value dotted.
"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/graphcast-interp")
S = json.load(open(f"{ROOT}/results/summ_rollouts.json"))
COL = {"old277_Jan": "0.45", "2795_Jan": "#1f77b4", "2795_Jul": "#6baed6", "2788_Jan": "#d62728", "2788_Jul": "#fc9272"}
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for lab, r in S.items():
  c = COL.get(lab, "k")
  sp = r["split"]
  L = sorted(int(k) for k in sp["base jet points"]["L"])
  for name, ls in (("base jet points", "o-"), ("own jet points", "s--")):
    lin = sp[name]["L"]
    axs[0].plot(L, [lin[str(x)] / lin["6"] for x in L], ls, color=c, ms=4,
                label=f"{lab} ({r['hemi']} jet)" if name == "base jet points" else None)
    axs[1].plot(L, [sp[name]["E"][str(x)] for x in L], ls, color=c, ms=4)
  axs[2].plot(L, [r["balance_corr_pulse_x0"][str(x)] for x in L], "o-", color=c, ms=4)
  axs[2].plot(L, [r["balance_corr_natural"][str(x)] for x in L], ":", color=c, lw=0.9)
for ax in axs:
  ax.set_xscale("log"); ax.set_xticks([6, 12, 24, 48, 72, 120]); ax.set_xticklabels(["6", "12", "24", "48", "72", "120"])
  ax.set_xlabel("lead (h)"); ax.axhline(0, color="k", lw=0.5)
axs[0].plot([], [], "k-", label="on the unedited jet's points"); axs[0].plot([], [], "k--", label="on each run's own jet")
axs[0].set_title("Sign-following part of the jet change\n(fraction of its 6 h value)", fontsize=10)
axs[1].set_title("Sign-independent part (m/s)\nsolid: unedited jet's points; dashed: own jet", fontsize=10)
axs[2].set_title("Geostrophic balance of the edit (corr)\ndotted: natural forecast anomalies", fontsize=10)
axs[0].legend(frameon=False, fontsize=7.5)
fig.suptitle("One-step jet-feature edits in 5-day GraphCast_small rollouts (13 starts per month)", fontsize=11)
fig.tight_layout()
path = f"{ROOT}/figures/rollouts_compare_jet_features.png"
fig.savefig(path, dpi=105); print(path)
