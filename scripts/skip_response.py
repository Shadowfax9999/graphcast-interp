"""Per-column response of the 6 h forecast to each input variable, split by path.

Usage: python scripts/skip_response.py [month=2020-01]
Held-out steps as in qlevel_swap.py: A = (ERA5 t-6, ERA5 t), C = (ERA5 t-6, GC t).
For V in q, T, z, u, v: S = A's inputs with V at time t replaced by C's (all levels).
  full: run S end to end (input residual + skip path + processor all see C's V)
  skip: run A with only its grid-node latents from S (as qlevel_swap.py)
  mesh: run A with only its processor output (mesh latents into the decoder) from S
d_in = V_A(t) - V_S(t) = ERA5 - GC; d_out = predicted V(t+6) under A minus under the swap.
InputsAndResiduals adds V(t) to the decoded change, so the full slope is
1 (identity) + the decoded change's response. Full slope = share of the input anomaly
the forecast keeps; skip and mesh slopes are each path's own contribution; the rest
(full - 1 - skip - mesh) is the decoder's nonlinearity between paths. Weighted (cos lat)
regression per level. For q also the share of the global-water anomaly kept per path.
Writes results/skip_response_<month>.json.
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
PATHS = ("full", "skip", "mesh")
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


def swap_at_t(iA, iC, name):
  out = iA.copy()
  out[name] = xarray.concat([iA[name].isel(time=slice(0, -1)), iC[name].isel(time=[-1])], dim="time")
  return out


zm, zg = jnp.zeros((10242, 1, 512), jnp.float32), jnp.zeros((181 * 360, 1, 512), jnp.float32)
end = np.datetime64((pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(np.datetime64(f"{month}-21T00"), end, np.timedelta64(6, "h"))
wlat = np.repeat(np.cos(np.deg2rad(np.arange(-90, 91, 1.0)))[:, None], 360, 1).ravel()
reg = {}           # (var, path, level) -> weighted sums
water = {p: [] for p in PATHS}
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
  for v, name in VARS.items():
    iS = swap_at_t(iA, iC, name)
    pF, mS, gS = run(iS, tA * np.nan, fA, zm, zg)
    preds = dict(full=pF, skip=run(iA, tA * np.nan, fA, zm, gS, mode="grid")[0],
                 mesh=run(iA, tA * np.nan, fA, mS, zg, mode="mesh")[0])
    d_in = (iA[name].isel(batch=0, time=-1) - iS[name].isel(batch=0, time=-1)).transpose("level", "lat", "lon").values
    VA = field(pA, name)
    for p, pr in preds.items():
      d_out = VA - field(pr, name)
      for j, L in enumerate(LEV):
        x, y = d_in[j].ravel(), d_out[j].ravel()
        s = reg.setdefault((v, p, L), np.zeros(6))
        s += [wlat.sum(), (wlat * x).sum(), (wlat * y).sum(), (wlat * x * x).sum(), (wlat * x * y).sum(), (wlat * y * y).sum()]
      if v == "q":
        win, wout = (W * d_in * area).sum(), (W * d_out * area).sum()
        water[p].append(float(wout / win))
    if v == "q":
      line.append("water kept " + " ".join(f"{p} {water[p][-1]:+.3f}" for p in PATHS))
  print(" ".join(line), flush=True)

summary = dict(levels=LEV, n=len(inits), response={})
for (v, p, L), (sw, sx, sy, sxx, sxy, syy) in reg.items():
  mx, my = sx / sw, sy / sw
  vx, vy, cxy = sxx / sw - mx ** 2, syy / sw - my ** 2, sxy / sw - mx * my
  summary["response"].setdefault(v, {}).setdefault(p, {})[str(L)] = dict(
      slope=float(cxy / vx), r2=float(cxy ** 2 / (vx * vy)), intercept=float(my - cxy / vx * mx),
      sd_in=float(np.sqrt(vx)), mean_d_in=float(mx))
for v in VARS:
  R = summary["response"][v]
  R["interaction"] = {str(L): dict(slope=R["full"][str(L)]["slope"] - 1 - R["skip"][str(L)]["slope"] - R["mesh"][str(L)]["slope"]) for L in LEV}
summary["q_water_kept"] = {p: dict(mean=float(np.mean(w)), se=float(np.std(w, ddof=1) / np.sqrt(len(w)))) for p, w in water.items()}
json.dump(dict(summary=summary, q_water_rows=water), open(f"{ROOT}/results/skip_response_{month}.json", "w"), indent=1)
print("slope of d_out on d_in (full = share kept; skip/mesh = path contributions; int = full-1-skip-mesh); R2 in brackets")
for v in VARS:
  R = summary["response"][v]
  print(f"--- {v}")
  for L in LEV:
    s = str(L)
    print(f"  {L:5d} full {R['full'][s]['slope']:+.3f} ({R['full'][s]['r2']:.2f})  skip {R['skip'][s]['slope']:+.3f} ({R['skip'][s]['r2']:.2f})"
          f"  mesh {R['mesh'][s]['slope']:+.3f} ({R['mesh'][s]['r2']:.2f})  int {R['interaction'][s]['slope']:+.3f}  sd_in {R['full'][s]['sd_in']:.3g}")
print("q global-water anomaly kept:", {p: round(x["mean"], 3) for p, x in summary["q_water_kept"].items()})
