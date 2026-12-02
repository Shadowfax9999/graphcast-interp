"""Which heights of input humidity drive the skip-path drying, and how does the per-column map respond?

Usage: python scripts/qlevel_swap.py [month=2020-01]
Held-out steps as in var_swap_test.py: A = (ERA5 t-6, ERA5 t), C = (ERA5 t-6, GC t).
1. For each of the 13 levels, swap q at that level only (time t, skip path only:
   grid-node latents from the modified inputs, processor from A) and score the water
   offset and share of the A -> C gap removed. The output change is also split by
   output level (column weights W_k of physmetrics' integral), giving a 13 x 13
   input-level -> output-level response matrix (% of global water).
2. Response map: with all-level q swapped (GC q in the skip path) vs A (ERA5 q), per
   grid column and level, d_in = q_ERA5(t) - q_GC(t) and d_out = predicted q(t+6)
   under A minus under the swap. A slope of d_out on d_in of -1 means the skip path
   removes all of ERA5's extra moisture; 0 means it ignores it; the intercept is a
   uniform shift. Weighted (cos lat) regression per level, plus 2-D histograms.
Writes results/qlevel_swap_<month>.json and results/qlevel_swap_<month>_hist.npz.
"""
import functools, json, os, sys, warnings
import jax, jax.numpy as jnp, numpy as np, pandas as pd, xarray, xarray_jax
import physmetrics_weather.physics_metrics as pm
from weathernext.weathernext1_graph import graphcast
from gc_common import ROOT, NLAT, NLON, LAT1D, RES, N_MESH, RTAG, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window, write_prediction

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
HOOK = {"grid": None, "swap": False, "cap": None}
_orig_m2g = graphcast.GraphCast._run_mesh2grid_gnn


def _m2g(self, mesh, grid):
  HOOK["cap"] = grid
  if HOOK["swap"]:
    grid = HOOK["grid"].astype(grid.dtype)
  return _orig_m2g(self, mesh, grid)


graphcast.GraphCast._run_mesh2grid_gnn = _m2g
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())
tc = ckpt.task_config


@functools.partial(jax.jit, static_argnames="swap")
def run(i, t, f, grid, swap=False):
  HOOK.update(grid=grid, swap=swap)
  pred = forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]
  return pred, HOOK["cap"]


def water(win, k, area):
  ds = win.isel(batch=0, time=k)
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  return float((pm._compute_tcwv(ds, ps, q_name="specific_humidity").transpose("lat", "lon").values * area).sum())


def col_weights(ds):
  """W[k, lat, lon], TCWV = sum_k W_k q_k (as in water_deficit.py)."""
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  lev = ds.level.values
  eye = xarray.DataArray(np.eye(len(lev))[:, :, None, None] * np.ones((1, 1, NLAT, NLON)),
                         dims=("k", "level", "lat", "lon"), coords={"level": lev, "lat": ds.lat, "lon": ds.lon})
  return pm._integrate_column(eye, lev, ps).transpose("k", "lat", "lon").values


def q_of(pred):   # predicted q at t+6, [level, lat, lon]
  q = pred["specific_humidity"].isel(batch=0, time=0).transpose("level", "lat", "lon")
  return np.asarray(xarray_jax.unwrap_data(q))


def swap_q(iA, iC, levels):
  out = iA.copy()
  q = iA.specific_humidity.copy(deep=True)
  nt = q.sizes["time"]
  for k in levels:
    q[dict(time=nt - 1, level=k)] = iC.specific_humidity[dict(time=nt - 1, level=k)]
  out["specific_humidity"] = q
  return out


zg = jnp.zeros((NLAT * NLON, 1, 512), jnp.float32)
end = np.datetime64((pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(np.datetime64(f"{month}-21T00"), end, np.timedelta64(6, "h"))
LEV = None
HIST_LEVELS = (1000, 925, 850, 700, 500, 300)
wlat = np.repeat(np.cos(np.deg2rad(LAT1D))[:, None], NLON, 1)
reg = {}           # level -> weighted sums for the regression
hists, ranges = {}, {}
rows = []
for n, t in enumerate(inits):
  E = stream_window(t - np.timedelta64(6, "h"), 2)
  area = pm.get_grid_cell_area(E, lat_name="lat", lon_name="lon").values
  i0, t0, f0 = one_step_split(tc, E, 0)
  C = write_prediction(E.copy(deep=True), run(i0, t0 * np.nan, f0, zg)[0], 2)
  iA, tA, fA = one_step_split(tc, E, 1); iC, tC, fC = one_step_split(tc, C, 1)
  LEV = [int(x) for x in iA.level.values]
  pA, _ = run(iA, tA * np.nan, fA, zg); pC, _ = run(iC, tC * np.nan, fC, zg)
  wE2, wC2 = water(E, 2, area), water(C, 2, area)
  era5 = (water(E, 3, area) - wE2) / wE2 * 100
  scratch = E.copy(deep=True)
  off = lambda p, base: (water(write_prediction(scratch, p, 3), 3, area) - base) / wE2 * 100 - era5
  W = col_weights(write_prediction(scratch, pA, 3).isel(batch=0, time=3))
  qA = q_of(pA)
  rec = dict(init=str(t)[:13], hour=int(str(t)[11:13]), A=off(pA, wE2), C=off(pC, wC2), level={}, matrix={})
  for k, L in enumerate(LEV + ["all"]):
    levels = range(len(LEV)) if L == "all" else [k]
    _, gS = run(swap_q(iA, iC, levels), tA * np.nan, fA, zg)
    pS, _ = run(iA, tA * np.nan, fA, gS, swap=True)
    rec["level"][str(L)] = off(pS, wE2)
    qS = q_of(pS)
    rec["matrix"][str(L)] = [float((W[j] * (qS[j] - qA[j]) * area).sum() / wE2 * 100) for j in range(len(LEV))]
    if L == "all":
      d_in = (iA.specific_humidity.isel(batch=0, time=-1) - iC.specific_humidity.isel(batch=0, time=-1)).transpose("level", "lat", "lon").values
      d_out = qA - qS
      for j, Lv in enumerate(LEV):
        x, y = d_in[j].ravel() * 1e3, d_out[j].ravel() * 1e3      # g/kg
        w = wlat.ravel()
        s = reg.setdefault(Lv, np.zeros(6))
        s += [w.sum(), (w * x).sum(), (w * y).sum(), (w * x * x).sum(), (w * x * y).sum(), (w * y * y).sum()]
        if Lv in HIST_LEVELS:
          if Lv not in ranges:
            lim = float(np.percentile(np.abs(x), 99.5)) * 1.5
            ranges[Lv] = lim
          lim = ranges[Lv]
          h, _, _ = np.histogram2d(x, y, bins=120, range=[[-lim, lim], [-lim, lim]], weights=w)
          hists[Lv] = hists.get(Lv, 0) + h
  rows.append(rec)
  print(f"{rec['init']} A {rec['A']:+.3f} C {rec['C']:+.3f} all {rec['level']['all']:+.3f} " +
        " ".join(f"{L}:{rec['level'][str(L)]:+.3f}" for L in LEV), flush=True)

ms = lambda v: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v))))
A, C = np.array([r["A"] for r in rows]), np.array([r["C"] for r in rows])
gap = (C - A).mean()
summary = dict(A=ms(A), C=ms(C), levels=LEV, n=len(rows))
for L in LEV + ["all"]:
  o = np.array([r["level"][str(L)] for r in rows])
  summary[f"q{L}"] = dict(offset=ms(o), frac_gap_removed=ms((o - A) / gap))
summary["sum_single_levels_frac"] = float(sum(summary[f"q{L}"]["frac_gap_removed"]["mean"] for L in LEV))
summary["matrix_pct"] = {str(L): list(np.mean([r["matrix"][str(L)] for r in rows], axis=0)) for L in LEV + ["all"]}
summary["response"] = {}
for Lv, (sw, sx, sy, sxx, sxy, syy) in reg.items():
  mx, my = sx / sw, sy / sw
  vx, vy, cxy = sxx / sw - mx ** 2, syy / sw - my ** 2, sxy / sw - mx * my
  summary["response"][str(Lv)] = dict(slope=float(cxy / vx), intercept_gkg=float(my - cxy / vx * mx), r2=float(cxy ** 2 / (vx * vy)),
                                      mean_d_in_gkg=float(mx), mean_d_out_gkg=float(my))
json.dump(dict(summary=summary, rows=rows), open(f"{ROOT}/results/qlevel_swap_{month}{RTAG}.json", "w"), indent=1)
np.savez(f"{ROOT}/results/qlevel_swap_{month}{RTAG}_hist.npz", **{f"h{L}": hists[L] for L in hists}, **{f"lim{L}": ranges[L] for L in ranges})
print(f"A {summary['A']['mean']:+.3f}  C {summary['C']['mean']:+.3f}")
for L in LEV + ["all"]:
  s = summary[f"q{L}"]
  print(f"  q{str(L):5s} gap removed {100 * s['frac_gap_removed']['mean']:+6.1f}% ± {100 * s['frac_gap_removed']['se']:.1f}")
print("sum of single levels:", round(100 * summary["sum_single_levels_frac"], 1), "%")
print("response (d_out vs d_in, g/kg): level slope intercept r2 mean_d_in mean_d_out")
for Lv in LEV:
  r = summary["response"][str(Lv)]
  print(f"  {Lv:5d} {r['slope']:+.3f} {r['intercept_gkg']:+.4f} {r['r2']:.3f} {r['mean_d_in_gkg']:+.4f} {r['mean_d_out_gkg']:+.4f}")
