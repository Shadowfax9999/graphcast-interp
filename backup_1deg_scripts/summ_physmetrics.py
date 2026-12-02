"""Summarise physmetrics_<feature>.jsonl: drift (%/day, physmetrics' definition) per condition,
paired differences vs base, the step-1 jump, and the balance RMSEs by lead."""
import collections, json, os, sys
import numpy as np
from physmetrics_weather.physics_metrics import compute_drift_slope

ROOT = os.path.expanduser("~/graphcast-interp")
feat = int(sys.argv[1])
rows = [json.loads(l) for l in open(f"{ROOT}/results/physmetrics_{feat}.jsonl")]
S = collections.defaultdict(dict)                 # (cond, init) -> lead -> row
for r in rows:
  S[(r["cond"], r["init"])][r["lead_h"]] = r
conds = ["era5", "base", "pulse_x0", "pulse_x4", "sust_x0", "ctrl_pulse_x4"]
inits = sorted({r["init"] for r in rows})
leads = sorted({r["lead_h"] for r in rows if r["lead_h"] > 0})


def drift(c, i, key):   # physmetrics pipeline: slope over model leads / first model lead value * 100
  v = np.array([S[(c, i)][L][key] for L in leads])
  return compute_drift_slope(np.array(leads, float), v) / v[0] * 100


out = {}
for key in ["dry_Eg", "water_kg", "energy_J"]:
  D = {c: np.array([drift(c, i, key) for i in inits]) for c in conds}
  print(f"\n{key} drift %/day over leads 6-120 h (mean ± s.e. over {len(inits)} inits); paired diff vs base")
  for c in conds:
    dd = D[c] - D["base"]
    print(f"  {c:14s} {D[c].mean():+.5f} ± {D[c].std(ddof=1)/np.sqrt(len(inits)):.5f}   "
          f"diff {dd.mean():+.5f} ± {dd.std(ddof=1)/np.sqrt(len(inits)):.5f}  (n>0: {(dd>0).sum()}/{len(inits)})")
  out[key] = {c: dict(mean=float(D[c].mean()), se=float(D[c].std(ddof=1) / np.sqrt(len(inits))),
                      diff_vs_base=float((D[c] - D["base"]).mean()),
                      diff_se=float((D[c] - D["base"]).std(ddof=1) / np.sqrt(len(inits))),
                      n_pos=int(((D[c] - D["base"]) > 0).sum())) for c in conds}
  print("  step-1 jump vs base at +6 h (% of value):",
        {c: round(float(np.mean([(S[(c, i)][6][key] - S[('base', i)][6][key]) / S[('base', i)][6][key] * 100 for i in inits])), 5) for c in conds[2:]})
  print("  change vs analysis at +120 h (%):",
        {c: round(float(np.mean([(S[(c, i)][120][key] - S[(c, i)][0][key]) / S[(c, i)][0][key] * 100 for i in inits])), 4) for c in conds})
for key in ["geo_rmse", "hydro_rmse"]:
  print(f"\n{key} by lead (mean over inits):")
  for L in [0, 6, 12, 24, 48, 120]:
    print(f"  {L:4d} h " + " ".join(f"{c}={np.mean([S[(c, i)][L][key] for i in inits]):.3f}" for c in conds))
json.dump(out, open(f"{ROOT}/results/physmetrics_{feat}_summary.json", "w"), indent=1)
