"""Dump chosen GraphCast_small processor layers for every 6h init time in a month, fp16.

Usage: python scripts/dump_month.py 2020-01 [layers, default 4,8,12,16]
Reads data/era5_1deg_stream/ (from fetch_era5_month.py). Writes
activations/YYYY-MM/layer00LL_YYYY-MM-DDTHH.npy, [10242, 512] float16, the file
naming graphcast-interpretability's NPYLayerActivationStream globs for
(layer_prefix="layer0012_"). Layer numbering as in dump_processor.py: 0 = processor
input, k = after message-passing step k. Per-step timing and 6h z500 RMSE go to
results/dump_YYYY-MM.jsonl. Resumable: init times whose files all exist are skipped.
"""
import dataclasses, json, os, sys, time
import jax, jax.numpy as jnp, numpy as np, pandas as pd, xarray
from weathernext.utils import data_utils
from weathernext.utils.legacy import deep_typed_graph_net as dtgn
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn

month = sys.argv[1]
LAYERS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "4,8,12,16").split(",")]
SRC = f"{ROOT}/data/era5_1deg_stream"
OUT = f"{ROOT}/activations/{month}"
os.makedirs(OUT, exist_ok=True)

CAPTURE = []
_orig_process, _orig_step = dtgn.DeepTypedGraphNet._process, dtgn.DeepTypedGraphNet._process_step

def _is_processor(module):
  return module.module_name.split("/")[-1] == "mesh_gnn"

def _process(self, latent_graph_0, processor_networks):
  if _is_processor(self):
    CAPTURE.append(latent_graph_0.nodes["mesh_nodes"].features)
  return _orig_process(self, latent_graph_0, processor_networks)

def _process_step(self, net, g):
  out = _orig_step(self, net, g)
  if _is_processor(self):
    CAPTURE.append(out.nodes["mesh_nodes"].features)
  return out

dtgn.DeepTypedGraphNet._process = _process
dtgn.DeepTypedGraphNet._process_step = _process_step

ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())

def run(i, t, f):
  CAPTURE.clear()
  pred = forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]
  assert len(CAPTURE) == 1 + ckpt.model_config.gnn_msg_steps, len(CAPTURE)
  return pred, jnp.stack([CAPTURE[k][:, 0, :] for k in LAYERS])  # [n_layers, n_mesh, latent]

fn = jax.jit(run)
static = xarray.load_dataset(f"{SRC}/static.nc")
start = np.datetime64(f"{month}-01T00")
end = np.datetime64((pd.Timestamp(start) + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(start, end, np.timedelta64(6, "h"))
six = np.timedelta64(6, "h")


def example(init):
  times = [init - six, init, init + six]
  ds = xarray.concat([xarray.load_dataset(f"{SRC}/{str(t)[:13]}.nc").drop_vars("time", errors="ignore")
                      for t in times], dim="time")
  ds = ds.assign_coords(time=np.array([0, 6, 12], dtype="timedelta64[h]").astype("timedelta64[ns]"))
  ds = ds.expand_dims("batch").assign_coords(datetime=(("batch", "time"), np.array(times, "datetime64[ns]")[None]))
  ds = xarray.merge([ds, static])
  return data_utils.extract_inputs_targets_forcings(
      ds, target_lead_times=slice("6h", "6h"), **dataclasses.asdict(ckpt.task_config))


log = open(f"{ROOT}/results/dump_{month}.jsonl", "a")
t_all = time.perf_counter()
for init in inits:
  tag = str(init)[:13]
  paths = [f"{OUT}/layer{k:04d}_{tag}.npy" for k in LAYERS]
  if all(os.path.exists(p) for p in paths):
    continue
  t0 = time.perf_counter()
  inputs, targets, forcings = example(init)
  t1 = time.perf_counter()
  pred, acts = jax.block_until_ready(fn(inputs, targets * np.nan, forcings))
  t2 = time.perf_counter()
  a = np.asarray(acts.astype(jnp.float32))
  a16 = a.astype(np.float16)
  for k, p in enumerate(paths):
    np.save(p, a16[k])
  t3 = time.perf_counter()
  z_p = pred["geopotential"].sel(level=500); z_t = targets["geopotential"].sel(level=500)
  w = np.cos(np.deg2rad(z_t.lat))
  rmse = float(np.sqrt((((z_p - z_t) ** 2) * w).sum() / (w * xarray.ones_like(z_t)).sum()))
  rec = dict(init=tag, load_s=t1 - t0, step_s=t2 - t1, save_s=t3 - t2, z500_rmse=rmse,
             max_abs=float(np.abs(a).max()), nonfinite_fp16=int((~np.isfinite(a16)).sum()))
  log.write(json.dumps(rec) + "\n"); log.flush()
  print(json.dumps(rec), flush=True)
print(f"done {len(inits)} inits in {time.perf_counter() - t_all:.0f} s; "
      f"peak_bytes_in_use={jax.devices()[0].memory_stats().get('peak_bytes_in_use')}")
