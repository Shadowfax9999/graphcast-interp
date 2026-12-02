"""Does the forecast follow its (t-6, t) trajectory? Shift t-6, t, or both by the same departure.

Usage: python scripts/tm6_response.py [month=2020-01]
Held-out steps as in skip_response.py. d = ERA5(t) - GC(t) for variable V (GC(t) = GraphCast's
forecast from the ERA5 pair). Starting from A = (ERA5 t-6, ERA5 t), subtract d at:
  t     (E(t-6),     E(t) - d)  = skip_response.py's swap
  tm6   (E(t-6) - d, E(t))
  both  (E(t-6) - d, E(t) - d)  = whole trajectory shifted, consistent in time
d_out = predicted V(t+6) under A minus under the shift; slope of d_out on d = share kept.
If the forecast extrapolated the trajectory, kept(both) ~ 1 and kept(t) + kept(tm6) ~ kept(both).
For tm6 the response is also split into skip and processor paths (as skip_response.py; there is
no identity term, because the residual adds the t input). Groups: q, T, z, u, v one at a time,
and "all" five shifted together (regressed per variable). q is clipped at 0 after shifting.
For q also the share of the global-water anomaly kept.
Writes results/tm6_response_<month>.json.
"""
import functools, json, os, sys, warnings
import jax, jax.numpy as jnp, numpy as np, pandas as pd, xarray, xarray_jax
import physmetrics_weather.physics_metrics as pm
from weathernext.weathernext1_graph import graphcast
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window, write_prediction

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
VARS = {"q": "specific_humidity", "T": "temperature", "z": "geopotential",
        "u": "u_component_of_wind", "v": "v_component_of_wind"}
GROUPS = {v: [v] for v in VARS}
GROUPS["all"] = list(VARS)
HOOK = {"mode": None, "mesh": None, "grid": None, "cap": None}
_orig_m2g = graphcast.GraphCast._run_mesh2grid_gnn


def _m2g(self, mesh, grid):
  HOOK["cap"] = (mesh, grid)
  if HOOK["mode"] == "mesh":
    mesh = HOOK["mesh"].astype(mesh.dtype)
  if HOOK["mode"] == "grid":
    grid = HOOK["grid"].astype(grid.dtype)
  return _orig_m2g(self, mesh, grid)


graphcast.GraphCast._run_mesh2grid_gnn = _m2g
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())
tc = ckpt.task_config


@functools.partial(jax.jit, static_argnames="mode")
def run(i, t, f, mesh, grid, mode=None):
  HOOK.update(mode=mode, mesh=mesh, grid=grid)
  pred = forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]
  return pred, HOOK["cap"][0], HOOK["cap"][1]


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
    out[name] = x.clip(min=0) if name == "specific_humidity" else x
  return out


zm, zg = jnp.zeros((10242, 1, 512), jnp.float32), jnp.zeros((181 * 360, 1, 512), jnp.float32)
end = np.datetime64((pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(np.datetime64(f"{month}-21T00"), end, np.timedelta64(6, "h"))
wlat = np.repeat(np.cos(np.deg2rad(np.arange(-90, 91, 1.0)))[:, None], 360, 1).ravel()
reg = {}           # (group, case, var, level) -> weighted sums
water = {}         # (group, case) -> list of global-water share kept
LEV = None
for t in inits:
  E = stream_window(t - np.timedelta64(6, "h"), 2)
  area = pm.get_grid_cell_area(E, lat_name="lat", lon_name="lon").values
  i0, t0, f0 = one_step_split(tc, E, 0)
  C = write_prediction(E.copy(deep=True), run(i0, t0 * np.nan, f0, zm, zg)[0], 2)
  iA, tA, fA = one_step_split(tc, E, 1); iC, _, _ = one_step_split(tc, C, 1)
  LEV = [int(x) for x in iA.level.values]
  pA, _, _ = run(iA, tA * np.nan, fA, zm, zg)
  W = col_weights(write_prediction(E.copy(deep=True), pA, 3).isel(batch=0, time=3))
  line = [str(t)[:13]]
  for g, vs in GROUPS.items():
    names = [VARS[v] for v in vs]
    preds = {}
    for when in ("t", "tm6", "both"):
      pS, mS, gS = run(shift(iA, iC, names, when), tA * np.nan, fA, zm, zg)
      preds[when] = pS
      if when == "tm6" and g != "all":
        preds["tm6_skip"] = run(iA, tA * np.nan, fA, zm, gS, mode="grid")[0]
        preds["tm6_mesh"] = run(iA, tA * np.nan, fA, mS, zg, mode="mesh")[0]
    for v in vs:
      name = VARS[v]
      d = (iA[name].isel(batch=0, time=-1) - iC[name].isel(batch=0, time=-1)).transpose("level", "lat", "lon").values
      VA = field(pA, name)
      for case, pr in preds.items():
        d_out = VA - field(pr, name)
        for j, L in enumerate(LEV):
          x, y = d[j].ravel(), d_out[j].ravel()
          s = reg.setdefault((g, case, v, L), np.zeros(6))
          s += [wlat.sum(), (wlat * x).sum(), (wlat * y).sum(), (wlat * x * x).sum(), (wlat * x * y).sum(), (wlat * y * y).sum()]
        if v == "q":
          water.setdefault((g, case), []).append(float((W * d_out * area).sum() / (W * d * area).sum()))
    if "q" in vs:
      line.append(f"[{g}] water kept " + " ".join(f"{c} {water[(g, c)][-1]:+.3f}" for c in preds))
  print(" ".join(line), flush=True)

summary = dict(levels=LEV, n=len(inits), response={})
for (g, case, v, L), (sw, sx, sy, sxx, sxy, syy) in reg.items():
  mx, my = sx / sw, sy / sw
  vx, vy, cxy = sxx / sw - mx ** 2, syy / sw - my ** 2, sxy / sw - mx * my
  summary["response"].setdefault(g, {}).setdefault(case, {}).setdefault(v, {})[str(L)] = dict(
      slope=float(cxy / vx), r2=float(cxy ** 2 / (vx * vy)))
summary["q_water_kept"] = {f"{g}/{c}": dict(mean=float(np.mean(w)), se=float(np.std(w, ddof=1) / np.sqrt(len(w))))
                           for (g, c), w in water.items()}
json.dump(dict(summary=summary, q_water_rows={f"{g}/{c}": w for (g, c), w in water.items()}),
          open(f"{ROOT}/results/tm6_response_{month}.json", "w"), indent=1)
print("share kept (slope of d_out on d), R2 in brackets; sum = t + tm6")
for g in GROUPS:
  for v in GROUPS[g]:
    R = summary["response"][g]
    print(f"--- shift {g}, response of {v}")
    for L in LEV:
      s = str(L)
      row = "  ".join(f"{c} {R[c][v][s]['slope']:+.3f} ({R[c][v][s]['r2']:.2f})" for c in R)
      print(f"  {L:5d} {row}  sum {R['t'][v][s]['slope'] + R['tm6'][v][s]['slope']:+.3f}")
print("q global-water anomaly kept:", {k: round(x["mean"], 3) for k, x in summary["q_water_kept"].items()})
