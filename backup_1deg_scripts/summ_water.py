"""Summarise water_<feature>: regional budgets of the model's water error and of each edit,
and the pattern correlation between the edit's change and the model's own deficit."""
import collections, json, os, sys
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
feat = int(sys.argv[1])
rows = [json.loads(l) for l in open(f"{ROOT}/results/water_{feat}.jsonl")]
M = np.load(f"{ROOT}/results/water_{feat}_maps.npz")
lat = np.arange(-90, 91, 1.0)
w = np.repeat(np.cos(np.deg2rad(lat))[:, None], 360, 1)
G = 1.233e16          # global water mass (kg), from physmetrics_277.jsonl
by = collections.defaultdict(list)
for r in rows:
  by[(r["field"], r["lead_h"])].append(r)
regions = ["global", "tropics", "nh_extra", "sh_extra", "in_foot", "out_foot"]
for L in sorted({r["lead_h"] for r in rows}):
  print(f"\n+{L} h: area-integrated TCWV change, % of global water (mean ± s.e. over {len(by[('model_minus_era5_%d' % L, L)])} inits)")
  print("  field".ljust(24) + "".join(r.rjust(17) for r in regions))
  for fld in [f"model_minus_era5_{L}", f"pulse_x0_minus_base_{L}", f"pulse_x4_minus_base_{L}", f"ctrl_pulse_x4_minus_base_{L}"]:
    s = "  " + fld.ljust(22)
    for r in regions:
      v = np.array([x[f"{r}_kg"] for x in by[(fld, L)]]) / G * 100
      s += f"{v.mean():+8.3f}±{v.std(ddof=1)/np.sqrt(len(v)):.3f}".rjust(17)
    print(s)
  err = M[f"model_minus_era5_{L}"]
  for c in ["pulse_x0", "pulse_x4", "ctrl_pulse_x4"]:
    e = M[f"{c}_minus_base_{L}"]
    def pc(a, b, m):
      a, b = a - (a * w * m).sum() / (w * m).sum(), b - (b * w * m).sum() / (w * m).sum()
      return float((a * b * w * m).sum() / np.sqrt((a * a * w * m).sum() * (b * b * w * m).sum()))
    allm = np.ones_like(w, bool)
    print(f"  pattern corr ({c} change, model error): global {pc(e, err, allm):+.2f}, "
          f"tropics {pc(e, err, np.abs(lat[:, None]) < 20 + 0 * w):+.2f}, NH extratropics {pc(e, err, (lat[:, None] >= 20) + 0 * w > 0):+.2f}")
print("\nfootprint covers %.1f%% of the globe (area-weighted mean over inits)" % (100 * (M['footprint'] * w).sum() / w.sum()))
