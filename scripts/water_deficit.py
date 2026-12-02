"""Where does GraphCast_small's first-step water deficit come from? Level x region budget.

Usage: python scripts/water_deficit.py [month=2020-01]
       python scripts/water_deficit.py inits:2010-01-01T00,... <label>
For every 6h init of the month: one unedited step, and the TCWV error vs ERA5 at
+6 h split exactly into
  humidity term, per level k:  W_k(ps_era5) * (q_pred_k - q_era5_k)
  surface-pressure term:       sum_k (W_k(ps_pred) - W_k(ps_era5)) * q_pred_k
where W_k are the column-integration weights of physmetrics' _integrate_column
(TCWV = sum_k W_k q_k, so the split is exact) and ps is derived from MSL as
physmetrics does. Writes, per init, area-integrated kg by level and region
(tropics |lat| < 20, NH / SH extratropics, land, ocean) to
results/water_deficit_<month>.jsonl, mean maps to results/water_deficit_<month>_maps.npz,
and per-mesh-node targets (nearest 1 deg point) for probing to
results/water_deficit_<month>_mesh.npz.
"""
import json, os, sys, time, warnings
import jax, numpy as np, pandas as pd, xarray, xarray_jax
import physmetrics_weather.physics_metrics as pm
from gc_common import ROOT, NLAT, NLON, LAT1D, RES, N_MESH, RTAG, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())
step = jax.jit(lambda i, t, f: forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0])

lat = LAT1D
LAT = np.repeat(lat[:, None], NLON, 1)
ml = np.load(f"{ROOT}/data/mesh_latlon_mesh{ckpt.model_config.mesh_size}.npy")
ilat, ilon = np.rint((ml[:, 0] + 90) / RES).astype(int), np.rint(np.mod(ml[:, 1], 360) / RES).astype(int) % NLON


def weights(ds, ps):
  """W[k, lat, lon] with TCWV = sum_k W_k q_k (physmetrics' trapezoid, truncated at ps)."""
  lev = ds.level.values
  eye = xarray.DataArray(np.eye(len(lev))[:, :, None, None] * np.ones((1, 1, NLAT, NLON)),
                         dims=("k", "level", "lat", "lon"), coords={"level": lev, "lat": ds.lat, "lon": ds.lon})
  return pm._integrate_column(eye, lev, ps).transpose("k", "lat", "lon").values


def state(ds):
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  q = ds.specific_humidity.transpose("level", "lat", "lon").values
  return q, weights(ds, ps)


if month.startswith("inits:"):    # explicit inits; outputs are labelled by the optional second argument
  inits = np.array([np.datetime64(x, "h") for x in month[6:].split(",")])
  month = sys.argv[2]
else:
  start = np.datetime64(f"{month}-01T00")
  end = np.datetime64((pd.Timestamp(start) + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
  inits = np.arange(start, end, np.timedelta64(6, "h"))
log = open(f"{ROOT}/results/water_deficit_{month}{RTAG}.jsonl", "w")
acc, mesh = {}, {k: [] for k in ("err_total", "err_hum", "err_ps", "model_inc", "era5_inc", "hum_by_level")}
t0 = time.perf_counter()
for init in inits:
  win = stream_window(init, 1)
  lsm = win.land_sea_mask.transpose("lat", "lon").values > 0.5
  i, t, f = one_step_split(ckpt.task_config, win, 0)
  pred = step(i, t * np.nan, f)
  p = win.isel(batch=0, time=2).copy()
  for v in pred.data_vars:
    p[v] = (pred[v].dims[2:], np.asarray(xarray_jax.unwrap_data(pred[v].isel(batch=0, time=0))))
  area = pm.get_grid_cell_area(win, lat_name="lat", lon_name="lon").values
  (qp, Wp), (qt, Wt), (q0, W0) = state(p), state(win.isel(batch=0, time=2)), state(win.isel(batch=0, time=1))
  hum = Wt * (qp - qt)                               # [k, lat, lon]
  ps_term = ((Wp - Wt) * qp).sum(0)
  tc_p, tc_t, tc_0 = (Wp * qp).sum(0), (Wt * qt).sum(0), (W0 * q0).sum(0)
  assert np.allclose(hum.sum(0) + ps_term, tc_p - tc_t, atol=1e-4)
  regions = dict(global_=np.ones_like(lsm), tropics=np.abs(LAT) < 20, nh_extra=LAT >= 20, sh_extra=LAT <= -20, land=lsm, ocean=~lsm)
  rec = dict(init=str(init)[:13], hour=int(str(init)[11:13]), levels=[int(x) for x in win.level.values],
             global_water_kg=float((tc_t * area).sum()))
  for r, m in regions.items():
    rec[f"hum_{r}"] = [float((hum[k] * area * m).sum()) for k in range(hum.shape[0])]
    rec[f"ps_{r}"] = float((ps_term * area * m).sum())
    rec[f"model_inc_{r}"] = float(((tc_p - tc_0) * area * m).sum())
    rec[f"era5_inc_{r}"] = float(((tc_t - tc_0) * area * m).sum())
  log.write(json.dumps(rec) + "\n")
  for k, v in dict(err_total=tc_p - tc_t, err_ps=ps_term, hum_by_level=hum).items():
    acc[k] = acc.get(k, 0) + v / len(inits)
  mesh["err_total"].append((tc_p - tc_t)[ilat, ilon]); mesh["err_hum"].append(hum.sum(0)[ilat, ilon])
  mesh["err_ps"].append(ps_term[ilat, ilon]); mesh["model_inc"].append((tc_p - tc_0)[ilat, ilon])
  mesh["era5_inc"].append((tc_t - tc_0)[ilat, ilon]); mesh["hum_by_level"].append(hum[:, ilat, ilon])
print(f"{len(inits)} inits in {time.perf_counter() - t0:.0f} s")
np.savez(f"{ROOT}/results/water_deficit_{month}{RTAG}_maps.npz", **acc)
np.savez(f"{ROOT}/results/water_deficit_{month}{RTAG}_mesh.npz", inits=np.array([str(x)[:13] for x in inits]),
         **{k: np.array(v, np.float32) for k, v in mesh.items()})
