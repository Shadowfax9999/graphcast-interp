"""Shift every state input (not only q, T, z, u, v) by its ERA5 - GC departure: is it kept then?

Usage: python scripts/allstate_response.py [month=2020-01]
As tm6_response.py (same held-out steps, d = ERA5(t) - GC(t), subtracted at t, t-6 or both),
with groups:
  q         q alone (reference, = tm6_response.py)
  five      q, T, z, u, v (reference, = tm6_response.py "all")
  allstate  every input that GraphCast also predicts: the five plus w, msl, 2 m T, 10 m winds and
            6 h precipitation. Forcings (TOA radiation, time of day) and static fields stay.
  notq      allstate except q: does predicted q follow the other inputs alone?
Share kept = slope of d_out on d per level, for q, T, z, u, v (for notq, q's d_out is still
regressed on q's d, i.e. how much of the q departure appears without touching q). q and 6 h
precipitation are clipped at 0 after shifting. For q also the share of the global-water anomaly.
Writes results/allstate_response_<month>.json.
"""
import functools, json, os, sys, warnings
import jax, jax.numpy as jnp, numpy as np, pandas as pd, xarray, xarray_jax
import physmetrics_weather.physics_metrics as pm
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window, write_prediction

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
VARS = {"q": "specific_humidity", "T": "temperature", "z": "geopotential",
        "u": "u_component_of_wind", "v": "v_component_of_wind"}
NONNEG = ("specific_humidity", "total_precipitation_6hr")
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())
tc = ckpt.task_config


@jax.jit
def run(i, t, f):
  return forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]


def col_weights(ds):
  """W[k, lat, lon], TCWV = sum_k W_k q_k (as in water_deficit.py)."""
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  lev = ds.level.values
  eye = xarray.DataArray(np.eye(len(lev))[:, :, None, None] * np.ones((1, 1, 181, 360)),
                         dims=("k", "level", "lat", "lon"), coords={"level": lev, "lat": ds.lat, "lon": ds.lon})
  return pm._integrate_column(eye, lev, ps).transpose("k", "lat", "lon").values


def field(pred, name):   # predicted V at t+6, [level, lat, lon]
  return np.asarray(xarray_jax.unwrap_data(pred[name].isel(batch=0, time=0).transpose("level", "lat", "lon")))


def shift(iA, iC, names, when):
  """Subtract d = A(t) - C(t) at time slots t-6 (0) and/or t (1)."""
  out = iA.copy()
  for name in names:
    d = iA[name].isel(time=-1) - iC[name].isel(time=-1)
    x = iA[name].copy(deep=True)
    for k in {"t": [1], "tm6": [0], "both": [0, 1]}[when]:
      x[dict(time=k)] = x.isel(time=k) - d
    out[name] = x.clip(min=0) if name in NONNEG else x
  return out


end = np.datetime64((pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(np.datetime64(f"{month}-21T00"), end, np.timedelta64(6, "h"))
wlat = np.repeat(np.cos(np.deg2rad(np.arange(-90, 91, 1.0)))[:, None], 360, 1).ravel()
reg, water = {}, {}
LEV = GROUPS = None
for t in inits:
  E = stream_window(t - np.timedelta64(6, "h"), 2)
  area = pm.get_grid_cell_area(E, lat_name="lat", lon_name="lon").values
  i0, t0, f0 = one_step_split(tc, E, 0)
  C = write_prediction(E.copy(deep=True), run(i0, t0 * np.nan, f0), 2)
  iA, tA, fA = one_step_split(tc, E, 1); iC, _, _ = one_step_split(tc, C, 1)
  pA = run(iA, tA * np.nan, fA)
  if GROUPS is None:
    LEV = [int(x) for x in iA.level.values]
    state = [v for v in pA.data_vars if v in iA.data_vars]
    GROUPS = {"q": ["specific_humidity"], "five": list(VARS.values()), "allstate": state,
              "notq": [v for v in state if v != "specific_humidity"]}
    print("state inputs:", state, flush=True)
  W = col_weights(write_prediction(E.copy(deep=True), pA, 3).isel(batch=0, time=3))
  line = [str(t)[:13]]
  for g, names in GROUPS.items():
    for when in ("t", "tm6", "both"):
      pS = run(shift(iA, iC, names, when), tA * np.nan, fA)
      for v, name in VARS.items():
        if g == "q" and v != "q":
          continue
        d = (iA[name].isel(batch=0, time=-1) - iC[name].isel(batch=0, time=-1)).transpose("level", "lat", "lon").values
        d_out = field(pA, name) - field(pS, name)
        for j, L in enumerate(LEV):
          x, y = d[j].ravel(), d_out[j].ravel()
          s = reg.setdefault((g, when, v, L), np.zeros(6))
          s += [wlat.sum(), (wlat * x).sum(), (wlat * y).sum(), (wlat * x * x).sum(), (wlat * x * y).sum(), (wlat * y * y).sum()]
        if v == "q":
          water.setdefault((g, when), []).append(float((W * d_out * area).sum() / (W * d * area).sum()))
    line.append(f"[{g}] " + " ".join(f"{w} {water[(g, w)][-1]:+.3f}" for w in ("t", "tm6", "both")))
  print(" ".join(line), flush=True)

summary = dict(levels=LEV, n=len(inits), groups=GROUPS, response={})
for (g, w, v, L), (sw, sx, sy, sxx, sxy, syy) in reg.items():
  mx, my = sx / sw, sy / sw
  vx, vy, cxy = sxx / sw - mx ** 2, syy / sw - my ** 2, sxy / sw - mx * my
  summary["response"].setdefault(g, {}).setdefault(w, {}).setdefault(v, {})[str(L)] = dict(
      slope=float(cxy / vx), r2=float(cxy ** 2 / (vx * vy)))
summary["q_water_kept"] = {f"{g}/{w}": dict(mean=float(np.mean(x)), se=float(np.std(x, ddof=1) / np.sqrt(len(x))))
                           for (g, w), x in water.items()}
json.dump(dict(summary=summary, q_water_rows={f"{g}/{w}": x for (g, w), x in water.items()}),
          open(f"{ROOT}/results/allstate_response_{month}.json", "w"), indent=1)
print("share kept (slope of d_out on d), R2 in brackets")
for g in GROUPS:
  for v in (["q"] if g == "q" else VARS):
    R = summary["response"][g]
    print(f"--- shift {g}, response of {v}")
    for L in LEV:
      print(f"  {L:5d} " + "  ".join(f"{w} {R[w][v][str(L)]['slope']:+.3f} ({R[w][v][str(L)]['r2']:.2f})" for w in ("t", "tm6", "both")))
print("q global-water anomaly kept:", {k: f"{x['mean']:+.3f}±{x['se']:.3f}" for k, x in summary["q_water_kept"].items()})
