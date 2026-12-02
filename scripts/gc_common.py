"""Shared loading for GraphCast runs: checkpoint, stats, data, one-step predictor.

The model is chosen by the environment variable GC_MODEL (default "small"):
  small        GraphCast_small, 1 deg, 13 levels, mesh 2to5, ERA5 in data/era5_1deg_stream
  full37       GraphCast, 0.25 deg, 37 levels, mesh 2to6, ERA5 in data/era5_025_37_stream
  operational  GraphCast_operational, 0.25 deg, 13 levels, mesh 2to6, HRES analyses (+ ERA5
               solar forcing and statics) in data/hres_025_stream
Grid constants NLAT, NLON, RES, LAT1D (ascending), N_MESH and the results tag RTAG
("" for small, "_<model>" otherwise) follow from it.
"""
import dataclasses, glob, os
import haiku as hk
import jax
import numpy as np
import xarray
from weathernext.utils import casting, checkpoint, data_utils, normalization
from weathernext.weathernext1_graph import graphcast

ROOT = os.path.expanduser("~/graphcast-interp")
BUCKET = f"{ROOT}/data/graphcast_bucket"
MODEL = os.environ.get("GC_MODEL", "small")
MODELS = {"small": ("GraphCast_small.npz", "era5_1deg_stream", 1.0, 5),
          "full37": ("GraphCast_full37.npz", "era5_025_37_stream", 0.25, 6),
          "operational": ("GraphCast_operational.npz", "hres_025_stream", 0.25, 6)}
PARAMS, STREAM, RES, MESH = MODELS[MODEL]
STREAM = f"{ROOT}/data/{STREAM}"
NLAT, NLON = int(round(180 / RES)) + 1, int(round(360 / RES))
LAT1D = np.linspace(-90, 90, NLAT)
N_MESH = 10 * 4 ** MESH + 2
RTAG = "" if MODEL == "small" else f"_{MODEL}"


def load_checkpoint():
  with open(f"{BUCKET}/params/{PARAMS}", "rb") as f:
    return checkpoint.load(f, graphcast.CheckPoint)


def load_stats():
  return {k: xarray.load_dataset(f"{BUCKET}/stats/{k}.nc").compute()
          for k in ("diffs_stddev_by_level", "mean_by_level", "stddev_by_level")}


def one_step_examples(task_config):
  """Yields (label, inputs, targets, forcings) for every 6h step in data/era5_1deg."""
  for path in sorted(glob.glob(f"{ROOT}/data/era5_1deg/*.nc")):
    ds = xarray.load_dataset(path, decode_timedelta=True).compute()
    for i in range(ds.sizes["time"] - 2):
      window = ds.isel(time=slice(i, i + 3))
      window = window.assign_coords(time=window.time - window.time[0])
      init = str(window.datetime.values[0, 1])[:13]
      inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
          window, target_lead_times=slice("6h", "6h"), **dataclasses.asdict(task_config))
      yield init, inputs, targets, forcings


def stream_window(init, n_steps=1):
  """Analyses from STREAM for `init` - 6h .. `init` + 6h * n_steps, in example layout."""
  src = STREAM
  six = np.timedelta64(6, "h")
  times = [init + six * k for k in range(-1, n_steps + 1)]
  ds = xarray.concat([xarray.load_dataset(f"{src}/{str(t)[:13]}.nc").drop_vars("time", errors="ignore")
                      for t in times], dim="time")
  ds = ds.assign_coords(time=(np.arange(len(times)) * 6).astype("timedelta64[h]").astype("timedelta64[ns]"))
  ds = ds.expand_dims("batch").assign_coords(datetime=(("batch", "time"), np.array(times, "datetime64[ns]")[None]))
  return xarray.merge([ds, xarray.load_dataset(f"{src}/static.nc")])


def one_step_split(task_config, window, s=0):
  """(inputs, targets, forcings) for the step whose inputs are window times s, s+1."""
  w = window.isel(time=slice(s, s + 3))
  w = w.assign_coords(time=w.time - w.time[0])
  return data_utils.extract_inputs_targets_forcings(
      w, target_lead_times=slice("6h", "6h"), **dataclasses.asdict(task_config))


def write_prediction(window, pred, k):
  """Overwrite window time index k with a one-step prediction, in place."""
  import xarray_jax
  for v in pred.data_vars:
    arr = xarray.DataArray(np.asarray(xarray_jax.unwrap_data(pred[v])), dims=pred[v].dims).transpose(*window[v].dims)
    ax = window[v].dims.index("time")
    window[v].data[(slice(None),) * ax + (k,)] = np.take(arr.values, 0, axis=ax)
  return window


def rollout(step_fn, task_config, window, step_args):
  """Autoregressive rollout over `window` (from stream_window), in place.

  Step s reads window times s, s+1 and its prediction overwrites time s+2, so
  later steps see the model's own state while forcings and derived inputs stay
  ERA5's. step_fn(inputs, targets_template, forcings, *step_args[s]) -> prediction.
  """
  for s, args in enumerate(step_args):
    i, t, f = one_step_split(task_config, window, s)
    write_prediction(window, step_fn(i, t * np.nan, f, *args), s + 2)
  return window


def stream_example(task_config, init):
  """(inputs, targets, forcings) for the 6h step from `init`, from STREAM."""
  return one_step_split(task_config, stream_window(init))


def make_one_step_fn(model_config, task_config, stats):
  """Normalised, bf16-cast GraphCast, one 6h step (no autoregressive wrapper)."""
  @hk.transform_with_state
  def forward(inputs, targets_template, forcings):
    predictor = graphcast.GraphCast(model_config, task_config)
    predictor = casting.Bfloat16Cast(predictor)
    predictor = normalization.InputsAndResiduals(predictor, **stats)
    return predictor(inputs, targets_template=targets_template, forcings=forcings)
  return forward
