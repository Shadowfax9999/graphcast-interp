"""Side-by-side key water numbers for two months (default 2020-01 vs 2020-07).

Usage: python scripts/compare_months.py [month_a=2020-01] [month_b=2020-07]
Reads results of water_deficit, era5_water_budget, grid_skip_test, var_swap_test, qlevel_swap
and perturb_shapes; prints a table and writes results/compare_months_<a>_<b>.json.
"""
import json, os, sys
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
A = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
B = sys.argv[2] if len(sys.argv) > 2 else "2020-07"


def load(month):
  r = lambda f: json.load(open(f"{ROOT}/results/{f}_{month}.json"))
  D = [json.loads(l) for l in open(f"{ROOT}/results/water_deficit_{month}.jsonl")]
  G = np.mean([x["global_water_kg"] for x in D])
  wb, gs, vs = r("era5_water_budget"), r("grid_skip_test")["summary"], r("var_swap_test")["summary"]
  ql, ps = r("qlevel_swap")["summary"], r("perturb_shapes")["summary"]
  lev = D[0]["levels"]
  hum = np.mean([x["hum_global_"] for x in D], axis=0) / G * 100
  out = {"global water (1e16 kg)": G / 1e16,
         "step-1 deficit vs analysis (%)": wb["steps_all"]["deficit_vs_analysis"]["mean"],
         "step-1 deficit vs ERA5 E-P (%)": wb["steps_all"]["deficit_vs_EminusP"]["mean"],
         "ERA5 E-P per 6 h (%)": wb["steps_all"]["E_minus_P"]["mean"],
         "ERA5 hourly residual 10 UTC (%)": wb["hourly_by_utc_hour_pct"]["10"]["resid"],
         "ERA5 hourly residual 22 UTC (%)": wb["hourly_by_utc_hour_pct"]["22"]["resid"]}
  for h in ("0", "6", "12", "18"):
    s = wb["steps_by_init_hour"][h]
    out[f"{int(h):02d}Z step: GC change / ERA5 change (%)"] = (s["model_inc"]["mean"], s["dW"]["mean"])
  out["deficit level of largest humidity loss (hPa)"] = lev[int(np.argmin(hum))]
  out["deficit share at 850+925 hPa"] = float((hum[lev.index(850)] + hum[lev.index(925)]) / hum.sum())
  out["offset A (ERA5,ERA5) (%)"] = gs["A"]["mean"]
  out["offset C (ERA5,GC) (%)"] = gs["C"]["mean"]
  out["grid-latent swap: gap removed"] = gs["grid_frac_gap_removed"]["mean"]
  out["processor swap: gap removed"] = gs["mesh_frac_gap_removed"]["mean"]
  out["q-only swap in skip path: gap removed"] = vs["q"]["frac_gap_removed"]["mean"]
  out["T-only swap in skip path: gap removed"] = vs["T"]["frac_gap_removed"]["mean"]
  sh = {L: ql[f"q{L}"]["frac_gap_removed"]["mean"] for L in ql["levels"]}
  out["q level with largest drying share (hPa)"] = max(sh, key=sh.get)
  out["drying share 850 / 925 / 700 hPa"] = (sh[850], sh[925], sh[700])
  out["skip-path q slope 850 / 500 hPa"] = (ql["response"]["850"]["slope"], ql["response"]["500"]["slope"])
  P = ps["response"]
  for c in ("d", "d_small", "d_large", "weather_q", "uniform_rel", "uniform_abs"):
    out[f"kept, {c}: q 850 / 500 hPa"] = (P[c]["q"]["850"]["proj"], P[c]["q"]["500"]["proj"])
  for c in ("d", "d_large", "uniform_rel", "uniform_abs"):
    out[f"global water kept, {c}"] = ps["q_water_kept"][c]["mean"]
  out["kept, weather_all: T / z / u 500 hPa"] = tuple(P["weather_all"][v]["500"]["proj"] for v in ("T", "z", "u"))
  return out


a, b = load(A), load(B)
fmt = lambda v: " / ".join(f"{x:+.3f}" if isinstance(x, float) else str(x) for x in v) if isinstance(v, (tuple, list)) else (f"{v:+.3f}" if isinstance(v, float) else str(v))
w = max(len(k) for k in a)
print(f"{'':{w}s}  {A:>24s}  {B:>24s}")
for k in a:
  print(f"{k:{w}s}  {fmt(a[k]):>24s}  {fmt(b[k]):>24s}")
json.dump({A: a, B: b}, open(f"{ROOT}/results/compare_months_{A}_{B}.json", "w"), indent=1)
