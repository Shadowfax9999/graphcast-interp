"""Does an SAE feature edit stay geostrophically balanced, and does it persist in a rollout?

Usage: python scripts/rollout_balance.py <sae_dir> <feature> <control_feature> [n_steps=20] [month=2020-01]
Autoregressive GraphCast_small rollouts (python loop over the one-step model, each
prediction written back into the ERA5 window so forcings and derived inputs stay
exact) from 00Z on days 1, 3, ..., 25 of the month, under:
  base        no edit
  pulse_x0    feature x0 at the first step only
  pulse_x4    feature x4 at the first step only
  sust_x0     feature x0 at every step
  ctrl_pulse_x4  control feature x4 at the first step only
Per lead and condition, against base at the same lead: mean delta |V250| on the
NH/SH jet (base >= 40 m/s, |lat| >= 15), RMS delta z500, z500 RMSE vs ERA5, and the
geostrophic balance of the 250 hPa change over 20-70N: with Vg = k x grad(Phi) / f,
  slope = <dV . dVg> / <|dVg|^2>,  corr = <dV . dVg> / sqrt(<|dV|^2><|dVg|^2>),
  ageo  = <|dV - dVg|^2> / <|dV|^2>   (cos-lat weighted).
Jet changes a sideways shift wouldn't register as slowing (see jet_metrics): speed on
each run's own jet points, band-mean speed and speed^2 over 20-70, zonal-mean jet maximum
and its latitude, for both hemispheres.
The same balance numbers for natural anomalies (base forecast minus the month's ERA5
mean, and ERA5 minus that mean) are the reference. Balance keys without a suffix are
for 20-70N; the same with _sh are for 20-70S.
Outputs: results/rollout_<feature><suffix>.jsonl and _maps.npz, with the suffix as in
intervene.py (_<month> outside the SAE's month, _<months> for a multi-month SAE).
"""
import json, os, sys, time
import jax, jax.numpy as jnp, numpy as np, xarray, xarray_jax
import sae_splice
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn, stream_window, one_step_split

d, feat, ctrl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 20
month = sys.argv[5] if len(sys.argv) > 5 else "2020-01"
cfg, _ = sae_splice.install(d, feat)
stag = ("_" + os.path.basename(d.rstrip("/")).split("_")[0] if len(cfg.get("months", [])) > 1 else "") + ("_mat" if cfg.get("matryoshka_prefixes") else "")
suf = ("" if month == cfg["month"] else f"_{month}") + stag
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())


@jax.jit
def step(i, t, f, alpha):
  sae_splice.reset(alpha)
  return forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]


ones = jnp.ones(sae_splice.SAE["n_features"], jnp.float32)
conds = {  # name -> (alpha at step 1, alpha at later steps)
    "base": (ones, ones),
    "pulse_x0": (sae_splice.alpha_for(feat, 0.0), ones),
    "pulse_x4": (sae_splice.alpha_for(feat, 4.0), ones),
    "sust_x0": (sae_splice.alpha_for(feat, 0.0), sae_splice.alpha_for(feat, 0.0)),
    "ctrl_pulse_x4": (sae_splice.alpha_for(ctrl, 4.0), ones),
}

# ---- geometry and geostrophic wind on the 1 deg grid ----
R, OMEGA, G = 6.371e6, 7.292e-5, 9.80665
lat = np.arange(-90, 91, 1.0)
LAT = np.repeat(lat[:, None], 360, 1)
w = np.cos(np.deg2rad(LAT))
dphi = np.deg2rad(1.0)
band = (LAT >= 20) & (LAT <= 70)
band_sh = (LAT <= -20) & (LAT >= -70)


def geostrophic(phi, band=band):
  f = 2 * OMEGA * np.sin(np.deg2rad(LAT))
  dy = np.gradient(phi, axis=0) / (R * dphi)
  dx = (np.roll(phi, -1, 1) - np.roll(phi, 1, 1)) / (2 * dphi * R * np.maximum(np.cos(np.deg2rad(LAT)), 1e-3))
  with np.errstate(divide="ignore", invalid="ignore"):   # f = 0 at the equator: keep only the band
    return np.where(band, -dy / f, 0.0), np.where(band, dx / f, 0.0)


def balance(du, dv, dphi_, band=band):
  ug, vg = geostrophic(dphi_, band)
  m = band * w
  dot = ((du * ug + dv * vg) * m).sum(); vv = ((du ** 2 + dv ** 2) * m).sum(); gg = ((ug ** 2 + vg ** 2) * m).sum()
  return dict(slope=float(dot / gg), corr=float(dot / np.sqrt(vv * gg)),
              ageo=float((((du - ug) ** 2 + (dv - vg) ** 2) * m).sum() / vv))


def wmean(x, m):
  return float((x * w * m).sum() / max((w * m).sum(), 1e-9))


def jet_metrics(ws, ws0):
  """Jet changes that a sideways shift of the jet doesn't register as slowing, per hemisphere:
  ownjet: mean speed on this run's own jet points (>= 40 m/s) minus the base's on its own;
  mean / ke: band-mean speed and speed^2 over 20-70 (unchanged by a pure displacement);
  zmax / zlat: the zonal-mean jet maximum (15-80) and its latitude."""
  out, zm, zm0 = {}, ws.mean(1), ws0.mean(1)
  for h, bm, hemi in (("nh", band, LAT >= 15), ("sh", band_sh, LAT <= -15)):
    out[f"dws_ownjet_{h}"] = wmean(ws, hemi & (ws >= 40)) - wmean(ws0, hemi & (ws0 >= 40))
    out[f"dmean_ws_{h}"] = wmean(ws, bm) - wmean(ws0, bm)
    out[f"dke_{h}"] = wmean(ws ** 2, bm) - wmean(ws0 ** 2, bm)
    sel = (lat >= 15) & (lat <= 80) if h == "nh" else (lat <= -15) & (lat >= -80)
    i, i0 = np.flatnonzero(sel)[zm[sel].argmax()], np.flatnonzero(sel)[zm0[sel].argmax()]
    out[f"dzmax_{h}"] = float(zm[i] - zm0[i0])
    out[f"dzlat_{h}"] = float(lat[i] - lat[i0])
  return out


def fields(ds, k):
  """u250, v250, phi250, z500 (gpm) at window time index k."""
  s = ds.isel(batch=0, time=k)
  return dict(u=s.u_component_of_wind.sel(level=250).values, v=s.v_component_of_wind.sel(level=250).values,
              phi=s.geopotential.sel(level=250).values, z=s.geopotential.sel(level=500).values / G)


# the month's ERA5 mean at 250 hPa (reference anomalies)
src = f"{ROOT}/data/era5_1deg_stream"
clim = {k: 0.0 for k in ("u", "v", "phi")}
files = sorted(f for f in os.listdir(src) if f.startswith(month))
for fn in files:
  s = xarray.load_dataset(f"{src}/{fn}")
  clim["u"] += s.u_component_of_wind.sel(level=250).values / len(files)
  clim["v"] += s.v_component_of_wind.sel(level=250).values / len(files)
  clim["phi"] += s.geopotential.sel(level=250).values / len(files)

inits = [np.datetime64(f"{month}-{d_:02d}T00") for d_ in range(1, 27, 2)]
log = open(f"{ROOT}/results/rollout_{feat}{suf}.jsonl", "w")
maps, map_init, map_leads = {}, f"{month}-07T00", (1, 4, 12, 20)
t0 = time.perf_counter()
for init in inits:
  truth = stream_window(init, N)
  runs = {}
  for name, (a_first, a_rest) in conds.items():
    win = truth.copy(deep=True)
    for s in range(N):
      i, t, f = one_step_split(ckpt.task_config, win, s)
      pred = step(i, t * np.nan, f, a_first if s == 0 else a_rest)
      for v in pred.data_vars:
        arr = xarray.DataArray(np.asarray(xarray_jax.unwrap_data(pred[v])), dims=pred[v].dims).transpose(*win[v].dims)
        ax = win[v].dims.index("time")
        win[v].data[(slice(None),) * ax + (s + 2,)] = np.take(arr.values, 0, axis=ax)
    runs[name] = win
  for s in range(N):
    k = s + 2
    b = fields(runs["base"], k); tr = fields(truth, k)
    ws0 = np.hypot(b["u"], b["v"])
    nh, sh = (LAT >= 15) & (ws0 >= 40), (LAT <= -15) & (ws0 >= 40)
    ref = dict(ref_forecast_anom=balance(b["u"] - clim["u"], b["v"] - clim["v"], b["phi"] - clim["phi"]),
               ref_era5_anom=balance(tr["u"] - clim["u"], tr["v"] - clim["v"], tr["phi"] - clim["phi"]),
               ref_forecast_anom_sh=balance(b["u"] - clim["u"], b["v"] - clim["v"], b["phi"] - clim["phi"], band_sh),
               ref_era5_anom_sh=balance(tr["u"] - clim["u"], tr["v"] - clim["v"], tr["phi"] - clim["phi"], band_sh))
    for name, win in runs.items():
      e = fields(win, k)
      dws = np.hypot(e["u"], e["v"]) - ws0
      rec = dict(init=str(init)[:13], cond=name, lead_h=6 * (s + 1),
                 dws_nh_jet=wmean(dws, nh), dws_sh_jet=wmean(dws, sh),
                 rms_dws_band=float(np.sqrt(wmean(dws ** 2, band))),
                 rms_dws_band_sh=float(np.sqrt(wmean(dws ** 2, band_sh))),
                 **jet_metrics(np.hypot(e["u"], e["v"]), ws0),
                 rms_dz500=float(np.sqrt(wmean((e["z"] - b["z"]) ** 2, np.ones_like(ws0)))),
                 rmse_z500=float(np.sqrt(wmean((e["z"] - tr["z"]) ** 2, np.ones_like(ws0)))))
      if name != "base":
        rec["balance"] = balance(e["u"] - b["u"], e["v"] - b["v"], e["phi"] - b["phi"])
        rec["balance_sh"] = balance(e["u"] - b["u"], e["v"] - b["v"], e["phi"] - b["phi"], band_sh)
      else:
        rec.update(ref)
      log.write(json.dumps(rec) + "\n")
      if str(init)[:13] == map_init and (s + 1) in map_leads and name in ("pulse_x0", "sust_x0", "ctrl_pulse_x4"):
        maps[f"{name}_lead{6 * (s + 1)}_dws"] = dws
        maps[f"{name}_lead{6 * (s + 1)}_dz250"] = (e["phi"] - b["phi"]) / G
        maps[f"base_lead{6 * (s + 1)}_ws"] = ws0
  log.flush()
  print(f"{str(init)[:13]} done, {time.perf_counter() - t0:.0f} s", flush=True)
np.savez(f"{ROOT}/results/rollout_{feat}{suf}_maps.npz", **maps)
