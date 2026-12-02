"""Does a 0.25-degree GraphCast fit on this GPU? One step, peak memory and time.

Usage: python scripts/memtest_025.py <params file in data/graphcast_bucket/params> <example .nc in .../dataset>
Loads the checkpoint and DeepMind's one-step example, builds the same bf16, normalised
one-step predictor as gc_common, runs it jitted three times, and reports peak device
memory, compile time and step time, plus z500 RMSE of the step vs the example's target.
Appends a line to results/memtest_025.jsonl. An out-of-memory error is recorded, not raised.
"""
import dataclasses, json, sys, time
import jax, numpy as np, xarray, xarray_jax
from weathernext.utils import checkpoint, data_utils
from weathernext.weathernext1_graph import graphcast
from gc_common import BUCKET, ROOT, load_stats, make_one_step_fn

pfile, efile = sys.argv[1], sys.argv[2]
rec = dict(params=pfile, example=efile, device=str(jax.devices()[0]))
with open(f"{BUCKET}/params/{pfile}", "rb") as f:
  ckpt = checkpoint.load(f, graphcast.CheckPoint)
mc, tc = ckpt.model_config, ckpt.task_config
rec.update(resolution=mc.resolution, mesh_size=mc.mesh_size, latent=mc.latent_size, levels=len(tc.pressure_levels),
           n_params=int(sum(np.size(x) for x in jax.tree_util.tree_leaves(ckpt.params))))
ds = xarray.load_dataset(f"{BUCKET}/dataset/{efile}").compute()
i, t, f = data_utils.extract_inputs_targets_forcings(ds, target_lead_times=slice("6h", "6h"), **dataclasses.asdict(tc))
forward = make_one_step_fn(mc, tc, load_stats())
step = jax.jit(lambda i, t, f: forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0])
dev = jax.devices()[0]
try:
  t0 = time.perf_counter(); pred = step(i, t * np.nan, f); jax.block_until_ready(pred); rec["first_call_s"] = time.perf_counter() - t0
  times = []
  for _ in range(2):
    t0 = time.perf_counter(); pred = step(i, t * np.nan, f); jax.block_until_ready(pred); times.append(time.perf_counter() - t0)
  rec["step_s"] = min(times)
  zp = np.asarray(xarray_jax.unwrap_data(pred.geopotential.sel(level=500)))
  z = (zp - t.geopotential.sel(level=500).transpose(*pred.geopotential.sel(level=500).dims).values) / 9.80665
  rec["z500_rmse_vs_target_gpm"] = float(np.sqrt((z ** 2).mean()))
  rec["fits"] = True
except Exception as e:                              # XlaRuntimeError RESOURCE_EXHAUSTED on OOM
  rec["fits"] = False; rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
st = dev.memory_stats() or {}
rec["peak_gb"] = st.get("peak_bytes_in_use", 0) / 1e9
rec["limit_gb"] = st.get("bytes_limit", 0) / 1e9
print(json.dumps(rec, indent=1))
open(f"{ROOT}/results/memtest_025.jsonl", "a").write(json.dumps(rec) + "\n")
