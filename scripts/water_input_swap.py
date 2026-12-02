"""Does the first-step water offset come from the ERA5 input pair? Swap one input for GraphCast's own state.

Usage: python scripts/water_input_swap.py [month=2020-01]
For each 6 h step t -> t+6 (t from the month's 12Z on day 1, so t-18 h is available),
GraphCast_small runs one step from four input pairs (earlier, later):
  A  (ERA5 t-6,  ERA5 t)    the usual first step
  B  (GC t-6,    ERA5 t)    earlier input = GraphCast's 6 h forecast from (ERA5 t-18, ERA5 t-12)
  C  (ERA5 t-6,  GC t)      later input  = GraphCast's 6 h forecast from (ERA5 t-12, ERA5 t-6)
  D  (GC t-6,    GC t)      both GraphCast's: step 3 of a rollout from (ERA5 t-18, ERA5 t-12)
The step's water change is global TCWV(t+6 prediction) - TCWV(later input), in % of
global water, with TCWV from physmetrics (MSL-derived surface pressure) as before;
ERA5's own analysis change over the same step is the reference.
Writes results/water_input_swap_<month>.jsonl.
"""
import json, os, sys, time, warnings
import jax, numpy as np, pandas as pd
import physmetrics_weather.physics_metrics as pm
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn, one_step_split, rollout, stream_window, write_prediction

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())
step = jax.jit(lambda i, t, f: forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0])
tc = ckpt.task_config


def predict(win, s):
  i, t, f = one_step_split(tc, win, s)
  return step(i, t * np.nan, f)


def water(win, k, area):
  ds = win.isel(batch=0, time=k)
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  return float((pm._compute_tcwv(ds, ps, q_name="specific_humidity").transpose("lat", "lon").values * area).sum())


start = np.datetime64(f"{month}-01T12")
end = np.datetime64((pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(start, end, np.timedelta64(6, "h"))
log = open(f"{ROOT}/results/water_input_swap_{month}.jsonl", "w")
t0 = time.perf_counter()
for t in inits:
  E = stream_window(t - np.timedelta64(12, "h"), 3)            # times t-18, t-12, t-6, t, t+6 = index 0..4
  area = pm.get_grid_cell_area(E, lat_name="lat", lon_name="lon").values
  gc_tm6 = predict(E, 0)                                        # GC(t-6) from ERA5 (t-18, t-12)
  gc_t = predict(E, 1)                                          # GC(t)   from ERA5 (t-12, t-6)
  A = write_prediction(E.copy(deep=True), predict(E, 2), 4)
  B = E.copy(deep=True); write_prediction(B, gc_tm6, 2); write_prediction(B, predict(B, 2), 4)
  C = E.copy(deep=True); write_prediction(C, gc_t, 3); write_prediction(C, predict(C, 2), 4)
  D = rollout(step, tc, E.copy(deep=True), [()] * 3)
  G = water(E, 3, area)
  pct = lambda x: x / G * 100
  rec = dict(init=str(t)[:13], hour=int(str(t)[11:13]), global_water_kg=G,
             era5=pct(water(E, 4, area) - water(E, 3, area)),
             A=pct(water(A, 4, area) - water(A, 3, area)), B=pct(water(B, 4, area) - water(B, 3, area)),
             C=pct(water(C, 4, area) - water(C, 3, area)), D=pct(water(D, 4, area) - water(D, 3, area)),
             # the input pairs themselves: apparent 6 h tendency later - earlier
             pair_A=pct(water(E, 3, area) - water(E, 2, area)), pair_B=pct(water(B, 3, area) - water(B, 2, area)),
             pair_C=pct(water(C, 3, area) - water(C, 2, area)), pair_D=pct(water(D, 3, area) - water(D, 2, area)),
             later_input_vs_era5=dict(C=pct(water(C, 3, area) - G), D=pct(water(D, 3, area) - G)))
  log.write(json.dumps(rec) + "\n"); log.flush()
print(f"{len(inits)} inits in {time.perf_counter() - t0:.0f} s")

R = [json.loads(l) for l in open(f"{ROOT}/results/water_input_swap_{month}.jsonl")]
ms = lambda v: f"{np.mean(v):+.3f}±{np.std(v, ddof=1) / np.sqrt(len(v)):.3f}"
print("step water change (% of global water); offset = change - ERA5 analysis change")
for h in (None, 0, 6, 12, 18):
  S = [r for r in R if h is None or r["hour"] == h]
  lab = "all" if h is None else f"{h:02d}Z"
  print(f"  {lab:4s} n={len(S):3d}  ERA5 {ms([r['era5'] for r in S])}  " +
        "  ".join(f"{c} {ms([r[c] for r in S])} (offset {ms([r[c] - r['era5'] for r in S])})" for c in "ABCD"))
print("input-pair apparent tendency (later - earlier):", {c: ms([r[f'pair_{c}'] for r in R]) for c in "ABCD"})
print("later input vs ERA5 at t:", {c: ms([r['later_input_vs_era5'][c] for r in R]) for c in "CD"})
