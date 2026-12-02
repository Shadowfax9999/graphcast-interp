"""Export a trained torch SAE to plain numpy for the JAX intervention code.

Usage (in .venv-sae): python scripts/export_sae.py <sae_dir>  ->  <sae_dir>/sae_weights.npz
enc_w [d_in, latent], dec_w [latent, d_in] with unit-norm rows (as SAE.forward uses
it with unit_norm_decoder=True), b_pre [d_in], k. Also saves the torch codes of the
first activation file so the JAX re-implementation can be checked against them.
"""
import glob, json, sys
import numpy as np, torch
from graphcast_interpretability.model import SAE
d = sys.argv[1]
cfg = json.load(open(f"{d}/config.json"))
state = torch.load(f"{d}/sae_final.pt", map_location="cpu")["model_state"]
W = state["dec.weight"]                                   # [d_in, latent]
W = W / W.norm(dim=0, keepdim=True).clamp_min(1e-8)
model = SAE(cfg["d_in"], cfg["latent"], cfg["k"], cfg["k_aux"]); model.load_state_dict(state); model.eval()
f = sorted(glob.glob(f"{d}/../../activations/{cfg['month']}/{cfg['layer_prefix']}*.npy"))[0]
with torch.no_grad():
  _, code, _ = model(torch.from_numpy(np.load(f).astype(np.float32)))
np.savez(f"{d}/sae_weights.npz", enc_w=state["enc.weight"].t().numpy(), dec_w=W.t().numpy(),
         b_pre=state["b_pre"].numpy(), k=cfg["k"], check_file=f, check_code=code.numpy())
print("exported", f)
