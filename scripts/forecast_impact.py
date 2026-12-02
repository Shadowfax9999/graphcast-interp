"""Does the first-step water loss matter for forecasts, and does a simple fix help?

Usage: python scripts/forecast_impact.py [month=2020-01] [n_steps=12]
Rollouts of n_steps (6 h each) from every 6 h init on days 21-25 of the month (held out
from the SAE/probe work), under:
  base        ERA5 (t-6, t) start, as normal
  own_start   ERA5 t-6, but the state at t replaced by GraphCast's own 6 h forecast from
              (t-12, t-6): the start the model "expects" (condition C of #17)
  fix_global  base, with step 1's specific humidity rescaled by one factor so global
              water at t+6 equals that at t (the loss restored; ERA5's global E - P over
              6 h is ~0.05%, small next to the ~0.25% loss)
  fix_band    the same rescaling done separately in each 10-degree latitude band
Fixes touch step 1 only. Scores vs ERA5 at every lead: global water bias (%), TCWV RMSE
and bias (kg/m2) with the RMSE split into large (Gaussian sigma 5 deg) and small scales,
q850 RMSE (g/kg), 6 h precipitation RMSE and mean bias (mm), z500 RMSE (gpm), T850 RMSE (K).
All area-weighted. Writes results/forecast_impact_<month>.jsonl and a summary json.
"""
import json, os, sys, time, warnings
import jax, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter
import physmetrics_weather.physics_metrics as pm
from gc_common import ROOT, NLAT, NLON, LAT1D, RES, N_MESH, RTAG, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window, write_prediction

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ckpt = load_checkpoint()
tc = ckpt.task_config
forward = make_one_step_fn(ckpt.model_config, tc, load_stats())
step = jax.jit(lambda i, t, f: forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0])
SIX = np.timedelta64(6, "h")
lat = LAT1D
LAT = np.repeat(lat[:, None], NLON, 1)
BANDS = [(lo, lo + 10) for lo in range(-90, 90, 10)]


def tcwv(win, k):
  ds = win.isel(batch=0, time=k)
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  return pm._compute_tcwv(ds, ps, q_name="specific_humidity").transpose("lat", "lon").values


def rescale_q(win, k, factor):
  """Multiply specific humidity at window time k by factor ([lat, lon] or scalar), in place."""
  q = win.specific_humidity
  ax_t, ax_lat, ax_lon = (q.dims.index(d) for d in ("time", "lat", "lon"))
  f = np.broadcast_to(factor, (NLAT, NLON))
  shape = [1] * q.ndim; shape[ax_lat], shape[ax_lon] = NLAT, NLON
  idx = [slice(None)] * q.ndim; idx[ax_t] = k
  q.data[tuple(idx)] = q.data[tuple(idx)] * f.reshape([s for i, s in enumerate(shape) if i != ax_t])


def run(win, fix=None):
  area = pm.get_grid_cell_area(win, lat_name="lat", lon_name="lon").values
  for s in range(N):
    i, t, f = one_step_split(tc, win, s)
    write_prediction(win, step(i, t * np.nan, f), s + 2)
    if s == 0 and fix:
      w0, w1 = tcwv(win, 1) * area, tcwv(win, 2) * area
      if fix == "global":
        factor = w0.sum() / w1.sum()
      else:
        factor = np.ones((NLAT, NLON))
        for lo, hi in BANDS:
          m = (LAT >= lo) & (LAT < hi if hi < 90 else LAT <= hi)
          factor[m] = w0[m].sum() / w1[m].sum()
      rescale_q(win, 2, factor)
  return win


def scores(win, truth, k, area):
  a = area / area.sum()
  rms = lambda x: float(np.sqrt((x ** 2 * a).sum()))
  sel = lambda w, v, lev=None: (w[v].isel(batch=0, time=k).sel(level=lev) if lev else w[v].isel(batch=0, time=k)).transpose("lat", "lon").values
  wp, wt = tcwv(win, k), tcwv(truth, k)
  d = wp - wt
  big = gaussian_filter(d, sigma=5 / RES, mode=("nearest", "wrap"))
  dp = sel(win, "total_precipitation_6hr") - sel(truth, "total_precipitation_6hr")
  return dict(water_bias_pct=float((wp * area).sum() / (wt * area).sum() * 100 - 100),
              tcwv_rmse=rms(d), tcwv_bias=float((d * a).sum()), tcwv_rmse_large=rms(big), tcwv_rmse_small=rms(d - big),
              q850_rmse=rms(sel(win, "specific_humidity", 850) - sel(truth, "specific_humidity", 850)) * 1e3,
              tp_rmse=rms(dp) * 1e3, tp_bias=float((dp * a).sum()) * 1e3,
              z500_rmse=rms(sel(win, "geopotential", 500) - sel(truth, "geopotential", 500)) / 9.80665,
              t850_rmse=rms(sel(win, "temperature", 850) - sel(truth, "temperature", 850)))


end = np.datetime64(f"{month}-26T00")
inits = np.arange(np.datetime64(f"{month}-21T00"), end, SIX)
log = open(f"{ROOT}/results/forecast_impact_{month}{RTAG}.jsonl", "w")
rows, t0 = [], time.perf_counter()
for t in inits:
  truth = stream_window(t, N)                     # t-6, t, t+6, ..., t+6N
  area = pm.get_grid_cell_area(truth, lat_name="lat", lon_name="lon").values
  prev = stream_window(t - SIX, 1)                # t-12, t-6, t
  i, tt, f = one_step_split(tc, prev, 0)
  own = write_prediction(prev.copy(deep=True), step(i, tt * np.nan, f), 2)
  starts = {"base": (truth.copy(deep=True), None), "fix_global": (truth.copy(deep=True), "global"),
            "fix_band": (truth.copy(deep=True), "band"), "own_start": (truth.copy(deep=True), None)}
  w_own = starts["own_start"][0]
  for v in own.data_vars:                          # time t := GraphCast's own forecast of it
    if "time" in own[v].dims and v in w_own and "time" in w_own[v].dims:
      ax = w_own[v].dims.index("time")
      src = own[v].isel(time=2).transpose(*[x for x in w_own[v].dims if x != "time"]).values
      w_own[v].data[(slice(None),) * ax + (1,)] = src
  for name, (win, fix) in starts.items():
    run(win, fix)
    for s in range(1, N + 1):
      rec = dict(init=str(t)[:13], hour=int(str(t)[11:13]), cond=name, lead_h=6 * s, **scores(win, truth, s + 1, area))
      log.write(json.dumps(rec) + "\n"); rows.append(rec)
  log.flush()
  print(f"{str(t)[:13]} done, {time.perf_counter() - t0:.0f} s", flush=True)

keys = [k for k in rows[0] if k not in ("init", "hour", "cond", "lead_h")]
summary = {}
for c in ("base", "own_start", "fix_global", "fix_band"):
  summary[c] = {L: {k: float(np.mean([r[k] for r in rows if r["cond"] == c and r["lead_h"] == L])) for k in keys}
                for L in range(6, 6 * N + 1, 6)}
json.dump(summary, open(f"{ROOT}/results/forecast_impact_{month}{RTAG}_summary.json", "w"), indent=1)
for k in keys:
  print(k)
  for c in summary:
    print(f"  {c:11s}", " ".join(f"{summary[c][L][k]:+8.3f}" for L in (6, 12, 24, 48, 72) if L in summary[c]))
