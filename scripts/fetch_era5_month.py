"""Stream WB2 analyses for one model's grid, one netCDF per 6h time.

Usage: python scripts/fetch_era5_month.py 2020-01
       python scripts/fetch_era5_month.py inits:2010-01-01T00,2010-01-03T00,...
       STREAM_OUT=<dir> python scripts/fetch_era5_month.py times:2010-12-01T00,2010-12-12T06,...
The model comes from GC_MODEL (see gc_common):
  small        WB2 0.25 deg ERA5 (13 levels), stride-4 subsample to 1 deg
  full37       WB2 0.25 deg ERA5, all 37 levels
  operational  WB2 0.25 deg HRES t0 analyses (13 levels); solar forcing and statics from ERA5
Writes <STREAM>/YYYY-MM-DDTHH.nc for every time needed to run one-step forecasts
initialised at each 6h time in the month (from 6h before the first init to 6h after
the last). Resumable: existing files are skipped.
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import gcsfs, numpy as np, pandas as pd, xarray as xr
from gc_common import MODEL, STREAM

WB13 = "weatherbench2/datasets/era5/1959-2022-wb13-6h-0p25deg-chunk-1.zarr-v2"
STORE, STRIDE = {"small": (WB13, 4), "full37": ("weatherbench2/datasets/era5/1959-2022-full_37-6h-0p25deg-chunk-1.zarr-v2", 1),
                 "operational": ("weatherbench2/datasets/hres_t0/forecasts_t0_analysis_2016-2022-6h-0p25deg-chunk-1.zarr", 1)}[MODEL]
TIME_VARS = ["2m_temperature", "mean_sea_level_pressure", "10m_v_component_of_wind",
             "10m_u_component_of_wind", "total_precipitation_6hr", "toa_incident_solar_radiation",
             "temperature", "geopotential", "u_component_of_wind", "v_component_of_wind",
             "vertical_velocity", "specific_humidity"]
STATIC_VARS = ["geopotential_at_surface", "land_sea_mask"]

month = sys.argv[1]
OUT = os.environ.get("STREAM_OUT", STREAM)   # e.g. a separate dir for seasonal background samples
os.makedirs(OUT, exist_ok=True)

six = np.timedelta64(6, "h")
if month.startswith("times:"):     # exactly these times, e.g. times:2010-12-01T00,2010-12-12T06
  times = np.array([np.datetime64(x, "h") for x in month[6:].split(",")])
elif month.startswith("inits:"):     # explicit inits, e.g. inits:2010-01-01T00,2010-01-03T00 -> t-6h, t, t+6h each
  inits = [np.datetime64(x, "h") for x in month[6:].split(",")]
  times = np.unique(np.concatenate([[t - six, t, t + six] for t in inits]))
else:
  start = np.datetime64(f"{month}-01T00")
  end = np.datetime64((pd.Timestamp(start) + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
  times = np.arange(start - six, end + np.timedelta64(1, "h"), six)

fs = gcsfs.GCSFileSystem(token="anon")
def open_store(store):
  s = xr.open_zarr(fs.get_mapper(store), chunks=None, zarr_format=2 if store.endswith("-v2") else None)
  s = s.isel(latitude=slice(None, None, STRIDE), longitude=slice(None, None, STRIDE))
  return s.rename(latitude="lat", longitude="lon").sortby("lat")


src = open_store(STORE)
era5 = src if MODEL != "operational" else open_store(WB13)   # statics (and, for HRES, solar forcing)

static_path = f"{OUT}/static.nc"
if not os.path.exists(static_path):
  era5[STATIC_VARS].load().to_netcdf(static_path)


def fetch(t):
  path = f"{OUT}/{str(t)[:13]}.nc"
  if os.path.exists(path):
    return 0
  if MODEL == "operational":   # HRES t0 has no solar forcing: ERA5's, on the same grid
    ds = src[[v for v in TIME_VARS if v != "toa_incident_solar_radiation"]].sel(time=t).load()
    toa = era5.toa_incident_solar_radiation.sel(time=t).load()
    ds["toa_incident_solar_radiation"] = (toa.dims, toa.values)
  else:
    ds = src[TIME_VARS].sel(time=t).load()
  ds["lat"] = ds.lat.astype("float32"); ds["lon"] = ds.lon.astype("float32")
  ds.to_netcdf(path + ".tmp", engine="h5netcdf")
  os.replace(path + ".tmp", path)
  return 1


t0 = time.perf_counter()
done = 0
with ThreadPoolExecutor(8) as pool:
  for n in pool.map(fetch, times):
    done += n
    if done and done % 10 == 0:
      print(f"{done} fetched, {time.perf_counter() - t0:.0f} s", flush=True)
print(f"{month}: {len(times)} times, {done} fetched in {time.perf_counter() - t0:.0f} s")
