"""Build GraphCast_small inputs (1 deg, 13 levels) for a few 2020 initial times.

Source: WeatherBench 2 ERA5 0.25 deg, wb13 levels, 6-hourly. The 1 deg grid is a
stride-4 subsample, which reproduces DeepMind's own 1 deg example file exactly
(checked on 2022-01-01T00: max abs diff 0 for z500, t2m, tp6).
Output layout matches dm_graphcast/graphcast/dataset/*res-1.0_levels-13*.nc.
"""
import os, sys, gcsfs, numpy as np, xarray as xr

STORE = "weatherbench2/datasets/era5/1959-2022-wb13-6h-0p25deg-chunk-1.zarr-v2"
OUT = os.path.expanduser("~/graphcast-interp/data/era5_1deg")
TIME_VARS = ["2m_temperature", "mean_sea_level_pressure", "10m_v_component_of_wind",
             "10m_u_component_of_wind", "total_precipitation_6hr", "toa_incident_solar_radiation",
             "temperature", "geopotential", "u_component_of_wind", "v_component_of_wind",
             "vertical_velocity", "specific_humidity"]
STATIC_VARS = ["geopotential_at_surface", "land_sea_mask"]
# each window: start, number of 6h times. n times -> n-2 one-step examples.
WINDOWS = [("2020-01-01T00", 5), ("2020-07-01T00", 3)]

fs = gcsfs.GCSFileSystem(token="anon")
src = xr.open_zarr(fs.get_mapper(STORE), chunks=None, zarr_format=2)
src = src.isel(latitude=slice(None, None, 4), longitude=slice(None, None, 4))
src = src.rename(latitude="lat", longitude="lon").sortby("lat")
os.makedirs(OUT, exist_ok=True)
for start, n in WINDOWS:
    t0 = np.datetime64(start)
    times = t0 + np.arange(n) * np.timedelta64(6, "h")
    path = f"{OUT}/source-era5_date-{start[:10]}_res-1.0_levels-13_steps-{n-2:02d}.nc"
    if os.path.exists(path):
        print("exists", path); continue
    ds = src[TIME_VARS].sel(time=times).load()
    ds = ds.expand_dims("batch").assign_coords(datetime=(("batch", "time"), times[None]))
    ds = ds.assign_coords(time=times - t0)
    for v in STATIC_VARS:
        ds[v] = src[v].load()
    ds = ds.transpose("batch", "time", "level", "lat", "lon", missing_dims="ignore")
    ds["lat"] = ds.lat.astype("float32"); ds["lon"] = ds.lon.astype("float32")
    ds.to_netcdf(path)
    print(path, os.path.getsize(path), dict(ds.sizes))
