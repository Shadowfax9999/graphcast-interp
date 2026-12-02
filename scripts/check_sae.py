"""Load the trained SAE the way graphcast-interpretability's demo does, then summarise its features."""
import glob, json, os, sys
import numpy as np, torch
from graphcast_interpretability.model import SAE, load_sae_params_from_torch
ROOT = os.path.expanduser("~/graphcast-interp")
d = sys.argv[1]
cfg = json.load(open(f"{d}/config.json"))
model = SAE(d_in=cfg["d_in"], latent=cfg["latent"], k_active=cfg["k"], k_aux=cfg["k_aux"])
missing = model.load_state_dict(torch.load(f"{d}/sae_final.pt", map_location="cpu")["model_state"], strict=True)
model = model.cuda().eval()
p = load_sae_params_from_torch(f"{d}/sae_final.pt", unit_norm_decoder=True, k_active=cfg["k"])
print("demo-style load ok; JAX params", p.enc_w.shape, p.dec_w.shape)
lat = np.load(f"{ROOT}/data/mesh_latlon_mesh5.npy")[:, 0]
files = sorted(glob.glob(f"{ROOT}/activations/{cfg['month']}/{cfg['layer_prefix']}*.npy"))
freq = np.zeros(cfg["latent"]); latsum = np.zeros(cfg["latent"]); n = 0
with torch.no_grad():
  for f in files:
    _, code, _ = model(torch.from_numpy(np.load(f).astype(np.float32)).cuda())
    on = (code > 0).float().cpu().numpy()
    freq += on.sum(0); latsum += on.T @ lat; n += on.shape[0]
dens = freq / n
mean_lat = latsum / np.maximum(freq, 1)
print("firing density: median %.2e, min %.2e, max %.3f; >10%%: %d, <1e-4: %d" % (
    np.median(dens), dens.min(), dens.max(), (dens > 0.1).sum(), (dens < 1e-4).sum()))
print("feature mean-latitude spread: |lat|>60: %d, |lat|<20: %d (mesh nodes: %.0f%% / %.0f%%)" % (
    (np.abs(mean_lat) > 60).sum(), (np.abs(mean_lat) < 20).sum(), 100 * (np.abs(lat) > 60).mean(), 100 * (np.abs(lat) < 20).mean()))
