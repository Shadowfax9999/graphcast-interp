"""Summarise water_deficit_<month>.jsonl: the +6 h TCWV error budget by level, region and init hour."""
import json, os, sys
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
R = [json.loads(l) for l in open(f"{ROOT}/results/water_deficit_{month}.jsonl")]
G = np.mean([r["global_water_kg"] for r in R])
lev = R[0]["levels"]
pct = lambda x: np.asarray(x) / G * 100
regions = ["global_", "tropics", "nh_extra", "sh_extra", "land", "ocean"]


def ms(v):
  v = np.asarray(v); return f"{v.mean():+.4f}±{v.std(ddof=1) / np.sqrt(len(v)):.4f}"


print(f"{len(R)} inits; +6 h TCWV error, % of global water (mean ± s.e.)")
print("total error: " + "  ".join(f"{r.strip('_')} {ms(pct([sum(x['hum_' + r]) + x['ps_' + r] for x in R]))}" for r in regions))
print("  of which humidity term: " + "  ".join(f"{r.strip('_')} {ms(pct([sum(x['hum_' + r]) for x in R]))}" for r in regions))
print("  of which surface-pressure term: " + "  ".join(f"{r.strip('_')} {ms(pct([x['ps_' + r] for x in R]))}" for r in regions))
print("6 h TCWV change, model vs ERA5 (global): model " + ms(pct([x["model_inc_global_"] for x in R])) + "  ERA5 " + ms(pct([x["era5_inc_global_"] for x in R])))
print("\nhumidity term by level (hPa), % of global water:")
print("  level " + "".join(r.strip("_").rjust(17) for r in regions))
for k, L in enumerate(lev):
  print(f"  {L:5d} " + "".join(ms(pct([x['hum_' + r][k] for x in R])).rjust(17) for r in regions))
print("\nby init hour (global total error | humidity | ps term | model inc | ERA5 inc):")
for h in (0, 6, 12, 18):
  S = [x for x in R if x["hour"] == h]
  print(f"  {h:02d}Z n={len(S)}: " + " | ".join(ms(pct(v)) for v in (
      [sum(x["hum_global_"]) + x["ps_global_"] for x in S], [sum(x["hum_global_"]) for x in S], [x["ps_global_"] for x in S],
      [x["model_inc_global_"] for x in S], [x["era5_inc_global_"] for x in S])))
