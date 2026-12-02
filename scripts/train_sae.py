"""Train a top-k SAE on one GraphCast_small layer with graphcast-interpretability's SAE code.

Usage (in .venv-sae): python scripts/train_sae.py [layer=12] [month=2020-01, or months joined by +] [tokens=100e6] [matryoshka|standard] [seed]
Uses their SAE, NPYLayerActivationStream, dead-latent tracking and decoder-gradient
projection; hyperparameters from their published config for
theodoremacmillan/sae-graphcast-k32-lat4096-lay08 (latent 4096, k 32, k_aux 512,
batch 8192, lr 3e-4, aux_alpha 1/32, 1000 steps per epoch). Their repo has no
training loop, so the loop here is ours: loss = MSE(recon, x_norm) + aux_alpha *
MSE(aux_recon, x_norm - recon), Adam. The last 4 days of each month are held out.
With several months ("2020-01+2020-07") config "month" is the first (what export_sae.py
and feature_fields.py default to) and "months" lists them all.
Saves {"model_state": ...} + config.json in the layout their demo notebook loads.
With "matryoshka" (Bussmann et al. 2025; as used by Mathai et al. 2610.07583) the same
top-k SAE is trained so that every prefix of the dictionary reconstructs on its own:
the MSE term becomes the mean over prefixes m in MAT_PREFIXES of
MSE(b_pre + code[:, :m] D[:m], x_norm), with the full dictionary the last prefix. Low
indices then hold the most widely useful features. Saved under ..._mat.
"""
import glob, json, os, shutil, sys, tempfile, time
import numpy as np, torch
from torch.utils.data import DataLoader
from graphcast_interpretability.model import (
    SAE, NPYLayerActivationStream, _project_decoder_grads_orthogonal, _renorm_decoder_columns_)

layer = int(sys.argv[1]) if len(sys.argv) > 1 else 12
months = (sys.argv[2] if len(sys.argv) > 2 else "2020-01").split("+")
month = months[0]
max_tokens = int(float(sys.argv[3])) if len(sys.argv) > 3 else int(100e6)
matryoshka = len(sys.argv) > 4 and sys.argv[4] == "matryoshka"
seed = int(sys.argv[5]) if len(sys.argv) > 5 else None   # None: unseeded, as the first SAEs were
MAT_PREFIXES = [128, 512, 1024, 2048, 4096]
ROOT = os.path.expanduser("~/graphcast-interp")
cfg = dict(layer_prefix=f"layer{layer:04d}_", month=month, months=months, latent=4096, k=32, k_aux=512, d_in=512,
           batch_size=8192, steps_per_epoch=1000, lr=3e-4, aux_alpha=1 / 32, num_workers=8,
           max_tokens=max_tokens, val_from=[f"{m}-28T00" for m in months],
           matryoshka_prefixes=MAT_PREFIXES if matryoshka else None)
save_dir = f"{ROOT}/sae/{'+'.join(months)}_layer{layer:04d}_k{cfg['k']}_lat{cfg['latent']}{'_mat' if matryoshka else ''}{f'_s{seed}' if seed is not None else ''}"
os.makedirs(save_dir, exist_ok=True)

# Their stream takes directories, so split train/val into two dirs of symlinks.
files = sorted(f for m in months for f in glob.glob(f"{ROOT}/activations/{m}/{cfg['layer_prefix']}*.npy"))
is_val = lambda f: any(f.split("_")[-1][:7] == v[:7] and f.split("_")[-1][:13] >= v for v in cfg["val_from"])
split = {"train": [f for f in files if not is_val(f)], "val": [f for f in files if is_val(f)]}
tmp = tempfile.mkdtemp(prefix="sae_split_")
dirs = {}
for name, fs in split.items():
  dirs[name] = f"{tmp}/{name}"; os.makedirs(dirs[name])
  for f in fs:
    os.symlink(f, f"{dirs[name]}/{os.path.basename(f)}")
cfg.update(n_train_files=len(split["train"]), n_val_files=len(split["val"]))
print({k: cfg[k] for k in ("layer_prefix", "n_train_files", "n_val_files", "max_tokens")})

dev = "cuda"
if seed is not None:
  torch.manual_seed(seed); cfg["seed"] = seed
model = SAE(cfg["d_in"], cfg["latent"], cfg["k"], cfg["k_aux"]).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])


def normalise(x):  # same per-sample normalisation as SAE.forward
  x = x - x.mean(dim=1, keepdim=True)
  return x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def evaluate():
  """FVU on held-out files, plus how many latents ever fire on them."""
  model.eval()
  se, var, fired, n = 0.0, 0.0, torch.zeros(cfg["latent"], dtype=torch.bool, device=dev), 0
  se_m = {m: 0.0 for m in MAT_PREFIXES}
  Wn = model.dec.weight / model.dec.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
  for f in split["val"]:
    x = normalise(torch.from_numpy(np.load(f).astype(np.float32)).to(dev))
    recon, code, _ = model(x)
    se += ((recon - x) ** 2).sum().item(); var += ((x - x.mean(0)) ** 2).sum().item()
    for m in MAT_PREFIXES:   # how well the first m features alone reconstruct (any SAE)
      se_m[m] += ((model.b_pre + code[:, :m] @ Wn[:, :m].t() - x) ** 2).sum().item()
    fired |= (code > 0).any(0); n += x.shape[0]
  model.train()
  return dict(val_fvu=se / var, val_latents_fired=int(fired.sum()), val_tokens=n,
              val_fvu_prefix={m: se_m[m] / var for m in MAT_PREFIXES})


log = open(f"{save_dir}/train_log.jsonl", "w")
tokens, step, epoch, t0 = 0, 0, 0, time.perf_counter()
while tokens < max_tokens:
  ds = NPYLayerActivationStream(dirs["train"], layer_prefix=cfg["layer_prefix"], d_in=cfg["d_in"],
                                batch_size=cfg["batch_size"], steps_per_epoch=cfg["steps_per_epoch"], seed=epoch + 1000 * (seed or 0))
  dl = DataLoader(ds, batch_size=None, num_workers=cfg["num_workers"], pin_memory=True)
  for xb in dl:
    x = xb.to(dev, non_blocking=True).float()
    xn = normalise(x)
    recon, code, aux_recon = model(x)
    mse = ((recon - xn) ** 2).sum(1).mean()
    aux = ((aux_recon - (xn - recon).detach()) ** 2).sum(1).mean() if model.dead_mask.any() else torch.zeros((), device=dev)
    rec_loss = mse
    if matryoshka:   # every prefix of the dictionary must reconstruct on its own
      Wn = model.dec.weight / model.dec.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
      rec_loss = torch.stack([((model.b_pre + code[:, :m] @ Wn[:, :m].t() - xn) ** 2).sum(1).mean()
                              for m in MAT_PREFIXES]).mean()
    loss = rec_loss + cfg["aux_alpha"] * aux
    opt.zero_grad(set_to_none=True)
    loss.backward()
    _project_decoder_grads_orthogonal(model)
    opt.step()
    _renorm_decoder_columns_(model)
    model.update_dead_mask(code, x.shape[0])
    tokens += x.shape[0]; step += 1
    if step % 500 == 0:
      fvu = (mse.item() / ((xn - xn.mean(0)) ** 2).sum(1).mean().item())
      rec = dict(step=step, tokens=tokens, train_fvu=fvu, aux=aux.item(),
                 dead=int(model.dead_mask.sum()), s=time.perf_counter() - t0)
      if step % 2500 == 0:
        rec.update(evaluate())
      log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
    if tokens >= max_tokens:
      break
  epoch += 1

final = dict(step=step, tokens=tokens, epochs=epoch, train_s=time.perf_counter() - t0,
             dead=int(model.dead_mask.sum()), **evaluate())
print(json.dumps(final))
torch.save({"model_state": model.state_dict(), "step": step, "tokens": tokens}, f"{save_dir}/sae_final.pt")
json.dump({**cfg, "final": final}, open(f"{save_dir}/config.json", "w"), indent=1)
shutil.rmtree(tmp)
