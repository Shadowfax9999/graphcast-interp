"""Per-step water change of the unedited rollout minus ERA5's, by lead (from physmetrics_<feature>.jsonl).

If GraphCast lost water every step, this would stay near the first-step value; if the
first step only relaxes ERA5's humidity onto the model's own equilibrium, it drops to ~0.
"""
import collections, json, os, sys
import numpy as np
ROOT = os.path.expanduser("~/graphcast-interp")
rows = [json.loads(l) for l in open(f"{ROOT}/results/physmetrics_{sys.argv[1]}.jsonl")]
S = collections.defaultdict(dict)
for r in rows:
  S[(r["cond"], r["init"])][r["lead_h"]] = r["water_kg"]
inits = sorted({r["init"] for r in rows})
for L in [6, 12, 18, 24, 30, 36, 48, 72, 96, 120]:
  d = np.array([((S[("base", i)][L] - S[("base", i)][L - 6]) - (S[("era5", i)][L] - S[("era5", i)][L - 6])) / S[("era5", i)][0] * 100 for i in inits])
  print(f"step ending +{L:3d} h: model minus ERA5 water change {d.mean():+.4f}% ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}  (n<0 {(d < 0).sum()}/{len(d)})")
late = np.array([[((S[("base", i)][L] - S[("base", i)][L - 6]) - (S[("era5", i)][L] - S[("era5", i)][L - 6])) / S[("era5", i)][0] * 100
                  for L in range(24, 121, 6)] for i in inits])
print(f"mean per step over +24..120 h: {late.mean():+.4f}% ± {late.mean(1).std(ddof=1) / np.sqrt(len(inits)):.4f}")
