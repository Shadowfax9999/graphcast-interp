"""Check that a model's stream files build a valid one-step example (no model run, CPU is fine).

Usage: GC_MODEL=<model> python scripts/check_stream.py <init, e.g. 2020-01-21T06>
Prints the input/target/forcing variables and shapes the checkpoint's task config
asks for, NaN counts, the grid constants, and global water at t from physmetrics.
"""
import sys, warnings
import numpy as np
import physmetrics_weather.physics_metrics as pm
from gc_common import MODEL, NLAT, NLON, N_MESH, RTAG, load_checkpoint, one_step_split, stream_window

warnings.filterwarnings("ignore")
init = np.datetime64(sys.argv[1], "h")
ckpt = load_checkpoint()
win = stream_window(init, 1)
i, t, f = one_step_split(ckpt.task_config, win, 0)
print(MODEL, "grid", NLAT, NLON, "mesh nodes", N_MESH, "tag", repr(RTAG))
for name, ds in (("inputs", i), ("targets", t), ("forcings", f)):
  print(name)
  for v in ds.data_vars:
    print(f"  {v:36s} {dict(ds[v].sizes)}  nan={int(np.isnan(ds[v].values).sum())}")
s = win.isel(batch=0, time=1)
ps = pm.derive_surface_pressure(s, s, lat_name="lat")
area = pm.get_grid_cell_area(win, lat_name="lat", lon_name="lon").values
w = (pm._compute_tcwv(s, ps, q_name="specific_humidity").transpose("lat", "lon").values * area).sum()
print(f"global water at {init}: {w:.4e} kg")
