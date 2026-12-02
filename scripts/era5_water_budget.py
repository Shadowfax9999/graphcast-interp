"""Is ERA5's 6-hourly global-water swing physical? Hourly global budget dW/dt vs E - P.

Usage: python scripts/era5_water_budget.py [month=2020-01]
From WeatherBench 2's hourly 1.5 deg conservative ERA5 store (global integrals are
preserved by conservative regridding): global total column water W (analysis,
instantaneous), and per hour precipitation P (accumulated over the hour ending at t)
and evaporation E = -LH / Lv from the mean surface latent heat flux over that hour.
If W changed only physically, W(t) - W(t-1) = E - P. The residual is ERA5's
analysis increments plus numerics; with 12 h 4D-Var windows (09-21 and 21-09 UTC)
it should show up at the window boundaries if it is the cause of the swing.
Then, if water_deficit_<month>.jsonl exists, GraphCast's water change per 6 h step
is scored against ERA5's analysis change and against ERA5's own E - P.
Writes results/era5_water_budget_<month>.json.
"""
import json, os, sys
import gcsfs, numpy as np, pandas as pd, xarray

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
STORE = "weatherbench2/datasets/era5/1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr"
LV, RHO_W = 2.501e6, 1000.0
start = pd.Timestamp(f"{month}-01") - pd.Timedelta("6h")
end = pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)

fs = gcsfs.GCSFileSystem(token="anon")
ds = xarray.open_zarr(fs.get_mapper(STORE), chunks=None, zarr_format=2)
ds = ds[["total_column_water", "total_column_water_vapour", "total_precipitation",
         "mean_surface_latent_heat_flux", "mean_vertically_integrated_moisture_divergence"]].sel(time=slice(start, end)).load()
lat = np.deg2rad(ds.latitude.values)
edges = np.clip(np.concatenate([[lat[0]], (lat[1:] + lat[:-1]) / 2, [lat[-1]]]), -np.pi / 2, np.pi / 2)
band = 6.371e6 ** 2 * np.deg2rad(360 / ds.sizes["longitude"]) * np.abs(np.diff(np.sin(edges)))     # [lat]
gint = lambda da: (da.transpose("time", "longitude", "latitude").values * band[None, None, :]).sum((1, 2))   # kg (or kg/s)

H = pd.DataFrame(index=pd.DatetimeIndex(ds.time.values))
H["W"], H["V"] = gint(ds.total_column_water), gint(ds.total_column_water_vapour)
H["P"] = gint(ds.total_precipitation) * RHO_W                                    # kg over the hour ending at t
H["E"] = gint(-ds.mean_surface_latent_heat_flux / LV) * 3600                     # kg over the hour ending at t
H["div"] = gint(ds.mean_vertically_integrated_moisture_divergence) * 3600         # should be ~0 globally
H["dW"] = H.W.diff()
H["resid"] = H.dW - (H.E - H.P)                                                  # analysis increment + numerics, per hour
G = H.W.mean()
pct = lambda x: x / G * 100

out = {"global_W_kg": float(G), "global_V_kg": float(H.V.mean()), "month": month}
hr = H.iloc[1:].groupby(H.index[1:].hour)
out["hourly_by_utc_hour_pct"] = {int(h): dict(dW=float(pct(g.dW.mean())), E_minus_P=float(pct((g.E - g.P).mean())),
                                              resid=float(pct(g.resid.mean())), resid_se=float(pct(g.resid.std(ddof=1)) / np.sqrt(len(g))))
                                 for h, g in hr}
out["hourly_div_global_pct_mean_abs"] = float(pct(H["div"].abs().mean()))

# 6 h steps t0 -> t0 + 6 h (hours t0+1 .. t0+6)
steps = []
for t0 in pd.date_range(f"{month}-01", end - pd.Timedelta("6h"), freq="6h"):
  win = H.loc[t0 + pd.Timedelta("1h"): t0 + pd.Timedelta("6h")]
  steps.append(dict(init=t0.strftime("%Y-%m-%dT%H"), hour=t0.hour,
                    dW=float(pct(H.W[t0 + pd.Timedelta("6h")] - H.W[t0])),
                    dV=float(pct(H.V[t0 + pd.Timedelta("6h")] - H.V[t0])),
                    E_minus_P=float(pct((win.E - win.P).sum())), resid=float(pct(win.resid.sum()))))
S = pd.DataFrame(steps)

# GraphCast's step change (13-level TCWV, % of its own global water) vs ERA5 analysis change and E - P,
# when water_deficit.py has been run for this month
cols = ["dW", "dV", "E_minus_P", "resid"]
gc_path = f"{ROOT}/results/water_deficit_{month}.jsonl"
if os.path.exists(gc_path):
  D = pd.DataFrame([json.loads(l) for l in open(gc_path)])
  D["model_inc"] = D.model_inc_global_ / D.global_water_kg * 100
  D["era5_inc_13lev"] = D.era5_inc_global_ / D.global_water_kg * 100
  S = S.merge(D[["init", "model_inc", "era5_inc_13lev"]], on="init")
  S["deficit_vs_analysis"] = S.model_inc - S.era5_inc_13lev
  S["deficit_vs_EminusP"] = S.model_inc - S.E_minus_P
  cols += ["era5_inc_13lev", "model_inc", "deficit_vs_analysis", "deficit_vs_EminusP"]
  out["corr_dV_vs_era5_13lev"] = float(np.corrcoef(S.dV, S.era5_inc_13lev)[0, 1])
ms = lambda v: dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))), n=int(len(v)))
out["steps_all"] = {c: ms(S[c]) for c in cols}
out["steps_by_init_hour"] = {int(h): {c: ms(g[c]) for c in cols} for h, g in S.groupby("hour")}
json.dump(out, open(f"{ROOT}/results/era5_water_budget_{month}.json", "w"), indent=1)
H.to_csv(f"{ROOT}/results/era5_water_budget_{month}_hourly.csv")

print(f"global W {G:.4e} kg, V {out['global_V_kg']:.4e} kg; |global moisture divergence| {out['hourly_div_global_pct_mean_abs']:.5f} %/h")
print("hourly, % of global water, by UTC hour: dW | E-P | residual")
for h, v in out["hourly_by_utc_hour_pct"].items():
  print(f"  {h:02d}  {v['dW']:+.4f} | {v['E_minus_P']:+.4f} | {v['resid']:+.4f} ± {v['resid_se']:.4f}")
print("6 h steps, % of global water (mean ± s.e.):")
for key, blk in [("all", out["steps_all"])] + [(f"{h:02d}Z", v) for h, v in out["steps_by_init_hour"].items()]:
  print(f"  {key:4s} " + "  ".join(f"{c} {blk[c]['mean']:+.3f}±{blk[c]['se']:.3f}" for c in cols))
if "corr_dV_vs_era5_13lev" in out:
  print("corr(ERA5 native dV, ERA5 13-level dTCWV) over steps:", round(out["corr_dV_vs_era5_13lev"], 3))
