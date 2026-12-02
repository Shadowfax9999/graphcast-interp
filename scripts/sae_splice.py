"""Splice a trained SAE into GraphCast's processor and edit features, error-preserving.

With x the mesh-node state after processor step `layer`, the SAE's per-node
normalisation (x - mean) / ||x - mean|| and its codes c,
    x' = x + ||x - mean|| * (alpha * c - c) @ D
so only the scaled features move and the SAE's reconstruction error stays in the
model. With recon=True, x is replaced by the SAE reconstruction instead.
Call install(sae_dir, feat) once, then reset(alpha, recon) at the start of every
traced forward pass; STATE["out"] holds the codes, feat_act and edit_norm of that pass.
"""
import json
import jax, jax.numpy as jnp, numpy as np
from weathernext.utils.legacy import deep_typed_graph_net as dtgn

STATE = {"step": 0, "alpha": None, "recon": None, "out": {}}
SAE = {}
_orig_step = dtgn.DeepTypedGraphNet._process_step


def sae_codes(xf):
  mu = xf.mean(-1, keepdims=True)
  xc = xf - mu
  nrm = jnp.maximum(jnp.linalg.norm(xc, axis=-1, keepdims=True), 1e-6)
  pre = jax.nn.relu(jnp.matmul(xc / nrm - SAE["b_pre"], SAE["enc_w"], precision="highest"))  # no TF32: match torch fp32
  kth = jax.lax.top_k(pre, SAE["k"])[0][..., -1:]
  return jnp.where(pre >= kth, pre, 0.0), mu, nrm


def edit(x):
  xf = x.astype(jnp.float32)
  code, mu, nrm = sae_codes(xf)
  code2 = code * STATE["alpha"]
  x_edit = xf + nrm * jnp.matmul(code2 - code, SAE["dec_w"], precision="highest")
  x_recon = mu + nrm * (jnp.matmul(code2, SAE["dec_w"], precision="highest") + SAE["b_pre"])
  out = jnp.where(STATE["recon"], x_recon, x_edit)
  STATE["out"].update(code=code, feat_act=code[:, 0, SAE["feat"]],
                      edit_norm=jnp.linalg.norm(out - xf, axis=-1).mean())
  return out.astype(x.dtype)


def _process_step(self, net, g):
  out = _orig_step(self, net, g)
  if self.module_name.split("/")[-1] == "mesh_gnn":
    STATE["step"] += 1
    if STATE["step"] == SAE["layer"]:
      n = out.nodes["mesh_nodes"]
      out = out._replace(nodes={**out.nodes, "mesh_nodes": n._replace(features=edit(n.features))})
  return out


def install(sae_dir, feat):
  """Load <sae_dir>/sae_weights.npz (from export_sae.py) and hook the processor."""
  cfg = json.load(open(f"{sae_dir}/config.json"))
  W = np.load(f"{sae_dir}/sae_weights.npz")
  SAE.update(enc_w=jnp.asarray(W["enc_w"]), dec_w=jnp.asarray(W["dec_w"]), b_pre=jnp.asarray(W["b_pre"]),
             k=int(W["k"]), layer=int(cfg["layer_prefix"][5:9]), feat=feat, n_features=W["enc_w"].shape[1])
  dtgn.DeepTypedGraphNet._process_step = _process_step
  return cfg, W


def uninstall():
  dtgn.DeepTypedGraphNet._process_step = _orig_step


def reset(alpha, recon=False):
  STATE.update(step=0, alpha=alpha, recon=recon, out={})


def alpha_for(features, scale):
  """Per-feature scale vector: `scale` for the given features, 1 elsewhere."""
  a = np.ones(SAE["n_features"], np.float32)
  a[np.atleast_1d(features)] = scale
  return jnp.asarray(a)
