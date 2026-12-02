"""Stream WB2 0.25 deg ERA5 and keep a 1 deg stride-4 subsample, one netCDF per 6h time.

Usage: python scripts/fetch_era5_month.py 2020-01
       python scripts/fetch_era5_month.py inits:2010-01-01T00,2010-01-03T00,...
Writes data/era5_1deg_stream/YYYY-MM-DDTHH.nc for every time needed to run one-step
forecasts initialised at each 6h time in the month (from 6h before the first init
to 6h after the last). Resumable: existing files are skipped. Only the 1 deg
subsample is stored; the 0.25 deg chunks are dropped after reading.
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import gcsfs, numpy as np, pandas as pd, xarray as xr

STORE = "weatherbench2/datasets/era5/1959-2022-wb13-6h-0p25deg-chunk-1.zarr-v2"
TIME_VARS = ["2m_temperature", "mean_sea_level_pressure", "10m_v_component_of_wind",
             "10m_u_component_of_wind", "total_precipitation_6hr", "toa_incident_solar_radiation",
             "temperature", "geopotential", "u_component_of_wind", "v_component_of_wind",
             "vertical_velocity", "specific_humidity"]
STATIC_VARS = ["geopotential_at_surface", "land_sea_mask"]

month = sys.argv[1]
OUT = os.path.expanduser("~/graphcast-interp/data/era5_1deg_stream")
os.makedirs(OUT, exist_ok=True)

six = np.timedelta64(6, "h")
if month.startswith("inits:"):     # explicit inits, e.g. inits:2010-01-01T00,2010-01-03T00 -> t-6h, t, t+6h each
  inits = [np.datetime64(x, "h") for x in month[6:].split(",")]
  times = np.unique(np.concatenate([[t - six, t, t + six] for t in inits]))
else:
  start = np.datetime64(f"{month}-01T00")
  end = np.datetime64((pd.Timestamp(start) + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
  times = np.arange(start - six, end + np.timedelta64(1, "h"), six)

fs = gcsfs.GCSFileSystem(token="anon")
src = xr.open_zarr(fs.get_mapper(STORE), chunks=None, zarr_format=2)
src = src.isel(latitude=slice(None, None, 4), longitude=slice(None, None, 4))
src = src.rename(latitude="lat", longitude="lon").sortby("lat")

static_path = f"{OUT}/static.nc"
if not os.path.exists(static_path):
  src[STATIC_VARS].load().to_netcdf(static_path)


def fetch(t):
  path = f"{OUT}/{str(t)[:13]}.nc"
  if os.path.exists(path):
    return 0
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
