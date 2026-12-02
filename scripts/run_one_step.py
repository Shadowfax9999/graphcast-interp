"""Run one 6h GraphCast_small step on the GPU; record compile time, step time, peak memory, skill."""
import json, os, time
import xarray
def xarray_ones(t): return xarray.ones_like(t)
import jax, numpy as np
from gc_common import ROOT, load_checkpoint, load_stats, one_step_examples, make_one_step_fn

ckpt = load_checkpoint()
print(ckpt.description); print(ckpt.model_config); print(ckpt.task_config.pressure_levels)
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())
dev = jax.devices()[0]
fn = jax.jit(lambda i, t, f: forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0])

results = []
for n, (init, inputs, targets, forcings) in enumerate(one_step_examples(ckpt.task_config)):
  tmpl = targets * np.nan
  t0 = time.perf_counter()
  pred = jax.block_until_ready(fn(inputs, tmpl, forcings))
  first = time.perf_counter() - t0
  times = []
  for _ in range(5):
    t0 = time.perf_counter()
    pred = jax.block_until_ready(fn(inputs, tmpl, forcings))
    times.append(time.perf_counter() - t0)
  pred = pred.compute() if hasattr(pred, "compute") else pred
  err = {}
  for v, lev in [("geopotential", 500), ("temperature", 850), ("2m_temperature", None), ("u_component_of_wind", 250)]:
    p, t = pred[v], targets[v]
    if lev: p, t = p.sel(level=lev), t.sel(level=lev)
    w = np.cos(np.deg2rad(t.lat))
    err[f"{v}{lev or ''}"] = float(np.sqrt(((p - t) ** 2 * w).sum() / (w * xarray_ones(t)).sum()))
  r = dict(init=init, first_call_s=first, step_s_median=float(np.median(times)), step_s_all=times, rmse=err)
  print(json.dumps(r)); results.append(r)
stats = dev.memory_stats()
out = dict(results=results, peak_bytes_in_use=stats.get("peak_bytes_in_use"), bytes_limit=stats.get("bytes_limit"),
           jax=jax.__version__, device=str(dev))
print(json.dumps({k: v for k, v in out.items() if k != "results"}))
json.dump(out, open(f"{ROOT}/results/one_step.json", "w"), indent=1)
