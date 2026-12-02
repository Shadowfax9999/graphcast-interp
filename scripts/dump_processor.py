"""Save GraphCast_small mesh-node embeddings after each of the 16 processor layers, one step, fp16.

Hook: DeepTypedGraphNet._process_step is wrapped so that, inside the "mesh_gnn"
module, the mesh-node features after each message-passing step (residual added)
are recorded and returned from the jitted function alongside the prediction.
layer00 = processor input (grid2mesh output); layer01..16 = after step k.
"""
import json, os, sys, time
import jax, jax.numpy as jnp, numpy as np
from weathernext.utils.legacy import deep_typed_graph_net as dtgn
from gc_common import ROOT, load_checkpoint, load_stats, one_step_examples, make_one_step_fn

CAPTURE = []
_orig_process, _orig_step = dtgn.DeepTypedGraphNet._process, dtgn.DeepTypedGraphNet._process_step

def _process(self, latent_graph_0, processor_networks):
  if self.module_name.split("/")[-1] == "mesh_gnn":
    CAPTURE.append(latent_graph_0.nodes["mesh_nodes"].features)
  return _orig_process(self, latent_graph_0, processor_networks)

def _process_step(self, net, g):
  out = _orig_step(self, net, g)
  if self.module_name.split("/")[-1] == "mesh_gnn":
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
  acts = jnp.stack(CAPTURE)  # [17, n_mesh, batch, latent], bf16
  return pred, acts

fn = jax.jit(run)
init, inputs, targets, forcings = next(one_step_examples(ckpt.task_config))
tmpl = targets * np.nan
pred, acts = jax.block_until_ready(fn(inputs, tmpl, forcings))
times = []
for _ in range(5):
  t0 = time.perf_counter(); pred, acts = jax.block_until_ready(fn(inputs, tmpl, forcings)); times.append(time.perf_counter() - t0)
print("acts", acts.shape, acts.dtype, "step with capture s", np.median(times))

a32 = np.asarray(acts.astype(jnp.float32))[:, :, 0, :]  # [17, n_mesh, latent]
out_dir = f"{ROOT}/activations/{init.replace(':', '')}"
os.makedirs(out_dir, exist_ok=True)
rows, t0 = [], time.perf_counter()
for k in range(a32.shape[0]):
  a16 = a32[k].astype(np.float16)
  path = f"{out_dir}/layer{k:02d}.npy"
  np.save(path, a16)
  rows.append(dict(layer=k, shape=list(a16.shape), bytes=os.path.getsize(path),
                   max_abs=float(np.abs(a32[k]).max()), rms=float(np.sqrt((a32[k] ** 2).mean())),
                   n_nonfinite_fp16=int((~np.isfinite(a16)).sum()),
                   fp16_rel_err=float(np.abs(a16.astype(np.float32) - a32[k]).max() / np.abs(a32[k]).max())))
save_s = time.perf_counter() - t0
for r in rows: print(json.dumps(r))
stats = jax.devices()[0].memory_stats()
out = dict(init=init, layers=rows, step_with_capture_s=float(np.median(times)), save_s=save_s,
           peak_bytes_in_use=stats.get("peak_bytes_in_use"))
json.dump(out, open(f"{ROOT}/results/dump_processor.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "layers"}))
