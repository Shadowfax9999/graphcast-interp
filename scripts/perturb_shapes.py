"""Is the one-step damping specific to the ERA5 - GC departure? Compare perturbation shapes.

Usage: python scripts/perturb_shapes.py [month=2020-01] [lag_days=5] [eps=0.1]
Held-out steps as before. A = (ERA5 t-6, ERA5 t). Each perturbation delta is added to A's inputs
at both times (a consistent shifted history), and the share kept is measured at t+6:
  d             q: GC(t) - ERA5(t)  (= allstate_response.py "q", both times)
  d_large       q: d smoothed (Gaussian, sigma 5 deg ~ 550 km, wrap in lon)
  d_small       q: d - d_large
  weather_q     q: eps * (ERA5(t' + k) - ERA5(t + k)) at each input time k, t' = t - lag_days
                (a real weather anomaly, scaled down to stay small)
  weather_q_x2  same with 2 * eps (linearity check)
  weather_all   every state input shifted by eps * the real anomaly (q, T, z, u, v reported)
  uniform_rel   q: +1% of A's own q everywhere (relative moistening)
  uniform_abs   q: + a constant per level, 1% of that level's global-mean q at t
Share kept per level: projection slope sum(w x y) / sum(w x x) (through the origin, works for
constant perturbations too) and the ordinary regression slope; x = delta at t, y = predicted
V(t+6) perturbed minus unperturbed, w = cos lat. For q also the share of the global-water
perturbation kept. q and 6 h precipitation are clipped at 0.
Writes results/perturb_shapes_<month>.json.
"""
import json, os, sys, warnings
import jax, numpy as np, pandas as pd, xarray, xarray_jax
from scipy.ndimage import gaussian_filter
import physmetrics_weather.physics_metrics as pm
from gc_common import ROOT, NLAT, NLON, LAT1D, RES, N_MESH, RTAG, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window, write_prediction

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
lag = int(sys.argv[2]) if len(sys.argv) > 2 else 5
eps = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
Q = "specific_humidity"
VARS = {"q": Q, "T": "temperature", "z": "geopotential", "u": "u_component_of_wind", "v": "v_component_of_wind"}
NONNEG = (Q, "total_precipitation_6hr")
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
  eye = xarray.DataArray(np.eye(len(lev))[:, :, None, None] * np.ones((1, 1, NLAT, NLON)),
                         dims=("k", "level", "lat", "lon"), coords={"level": lev, "lat": ds.lat, "lon": ds.lon})
  return pm._integrate_column(eye, lev, ps).transpose("k", "lat", "lon").values


def field(pred, name):   # predicted V at t+6, [level, lat, lon]
  return np.asarray(xarray_jax.unwrap_data(pred[name].isel(batch=0, time=0).transpose("level", "lat", "lon")))


def at_t(inp, name):     # input V at t, [level, lat, lon]
  return inp[name].isel(batch=0, time=-1).transpose("level", "lat", "lon").values


def perturb(iA, deltas):
  """deltas: {name: array shaped like iA[name]}; returns perturbed inputs."""
  out = iA.copy()
  for name, dl in deltas.items():
    x = iA[name].values + dl
    out[name] = iA[name].copy(data=np.maximum(x, 0) if name in NONNEG else x)
  return out


def both_times(iA, name, f):  # same [level, lat, lon] field at both input times
  return xarray.DataArray(f, dims=("level", "lat", "lon")).broadcast_like(iA[name]).transpose(*iA[name].dims).values


end = np.datetime64((pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(np.datetime64(f"{month}-21T00"), end, np.timedelta64(6, "h"))
wlat2 = np.repeat(np.cos(np.deg2rad(LAT1D))[:, None], NLON, 1)
wlat = wlat2.ravel()
reg, water, LEV, state = {}, {}, None, None
for t in inits:
  E = stream_window(t - np.timedelta64(6, "h"), 2)
  area = pm.get_grid_cell_area(E, lat_name="lat", lon_name="lon").values
  i0, t0, f0 = one_step_split(tc, E, 0)
  C = write_prediction(E.copy(deep=True), run(i0, t0 * np.nan, f0), 2)
  iA, tA, fA = one_step_split(tc, E, 1); iC, _, _ = one_step_split(tc, C, 1)
  iW = one_step_split(tc, stream_window(t - np.timedelta64(lag, "D") - np.timedelta64(6, "h"), 2), 1)[0]
  pA = run(iA, tA * np.nan, fA)
  if state is None:
    LEV = [int(x) for x in iA.level.values]
    state = [v for v in pA.data_vars if v in iA.data_vars]
  W = col_weights(write_prediction(E.copy(deep=True), pA, 3).isel(batch=0, time=3))
  qA = at_t(iA, Q)
  d = at_t(iC, Q) - qA
  d_large = gaussian_filter(d, sigma=(0, 5 / RES, 5 / RES), mode=("nearest", "nearest", "wrap"))
  qmean = (qA * wlat2).sum(axis=(1, 2)) / wlat2.sum()
  wx = lambda names, e: {n: e * (iW[n].values - iA[n].values) for n in names}
  CASES = {"d": {Q: both_times(iA, Q, d)}, "d_large": {Q: both_times(iA, Q, d_large)},
           "d_small": {Q: both_times(iA, Q, d - d_large)},
           "weather_q": wx([Q], eps), "weather_q_x2": wx([Q], 2 * eps), "weather_all": wx(state, eps),
           "uniform_rel": {Q: 0.01 * iA[Q].values},
           "uniform_abs": {Q: both_times(iA, Q, np.broadcast_to(0.01 * qmean[:, None, None], qA.shape).copy())}}
  line = [str(t)[:13]]
  for case, deltas in CASES.items():
    pP = run(perturb(iA, deltas), tA * np.nan, fA)
    for v, name in VARS.items():
      if name not in deltas:
        continue
      x3 = xarray.DataArray(deltas[name], dims=iA[name].dims).isel(batch=0, time=-1).transpose("level", "lat", "lon").values
      y3 = field(pP, name) - field(pA, name)
      for j, L in enumerate(LEV):
        x, y = x3[j].ravel(), y3[j].ravel()
        s = reg.setdefault((case, v, L), np.zeros(6))
        s += [wlat.sum(), (wlat * x).sum(), (wlat * y).sum(), (wlat * x * x).sum(), (wlat * x * y).sum(), (wlat * y * y).sum()]
      if v == "q":
        water.setdefault(case, []).append(float((W * y3 * area).sum() / (W * x3 * area).sum()))
    line.append(f"{case} {water[case][-1]:+.3f}")
  print(" ".join(line), flush=True)

summary = dict(levels=LEV, n=len(inits), lag_days=lag, eps=eps, response={})
for (case, v, L), (sw, sx, sy, sxx, sxy, syy) in reg.items():
  mx, my = sx / sw, sy / sw
  vx, vy, cxy = sxx / sw - mx ** 2, syy / sw - my ** 2, sxy / sw - mx * my
  summary["response"].setdefault(case, {}).setdefault(v, {})[str(L)] = dict(
      proj=float(sxy / sxx), slope=float(cxy / vx) if vx > 1e-12 * sxx / sw else None,
      r2=float(cxy ** 2 / (vx * vy)) if vx > 1e-12 * sxx / sw and vy > 0 else None,
      rms_x=float(np.sqrt(sxx / sw)), mean_x=float(mx))
summary["q_water_kept"] = {c: dict(mean=float(np.mean(w)), se=float(np.std(w, ddof=1) / np.sqrt(len(w)))) for c, w in water.items()}
json.dump(dict(summary=summary, q_water_rows=water), open(f"{ROOT}/results/perturb_shapes_{month}{RTAG}.json", "w"), indent=1)
print("share kept (projection slope; regression slope, R2 in brackets; rms of delta)")
for case, R in summary["response"].items():
  for v in R:
    print(f"--- {case}, response of {v}")
    for L in LEV:
      r = R[v][str(L)]
      sl = f"{r['slope']:+.3f} ({r['r2']:.2f})" if r["slope"] is not None else "   n/a"
      print(f"  {L:5d} proj {r['proj']:+.3f}  reg {sl}  rms {r['rms_x']:.3g}")
print("q global-water perturbation kept:", {c: f"{x['mean']:+.3f}±{x['se']:.3f}" for c, x in summary["q_water_kept"].items()})
