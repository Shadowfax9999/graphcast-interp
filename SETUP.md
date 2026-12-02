# graphcast-interp — week-1 setup

Set up on 2026-10-20 in WSL2 Ubuntu 26.04 on Charlie's PC (RTX 5080 16 GB, Core Ultra 9 285K).
Everything is under `~/graphcast-interp` in the WSL ext4 filesystem, not under `/mnt/c`.

**Result: GraphCast_small fits easily.** One 6-hour step peaks at **1.16 GB** of JAX device memory,
or 1.43 GB with all 17 processor tensors captured. A step takes **72 ms** once compiled. Each layer
is **10.49 MB per step** in fp16. Two years of 6-hourly steps come to **30.7 GB for one layer** and
**491 GB for all 16**.

## Layout

```
~/graphcast-interp/
  .venv/            JAX env: weathernext (GraphCast), PhysMetrics.Weather; Python 3.12
  .venv-sae/        torch env: MacMillan's SAE code (kept apart from JAX's CUDA wheels)
  envs/intermediate_decoding/   conda env from intermediate-decoding/environment.yml (has cdo)
  repos/            the four cloned repos
  data/graphcast_bucket/        GraphCast_small checkpoint, normalisation stats, DeepMind 1° example
  data/era5_1deg/               2020 ERA5 sample built from WeatherBench 2
  scripts/          make_era5_sample.py, gc_common.py, run_one_step.py, dump_processor.py
  activations/2020-01-01T06/    layer00..16.npy (one step, fp16)
  results/          one_step.json, dump_processor.json, nvidia-smi traces
```

## Exact versions

| Component | Version |
|---|---|
| Windows GPU driver | 610.60 (nvidia-smi in WSL: 610.47.03, CUDA UMD 13.3) |
| GPU | RTX 5080, 16303 MiB, compute capability 12.0 (Blackwell) |
| WSL kernel / distro | 6.18.33.1-microsoft-standard-WSL2 / Ubuntu 26.04 LTS |
| WSL memory | 31 GB visible (WSL default of half the 64 GB; there's no `.wslconfig`) |
| uv | 0.13.4 |
| Python (.venv, .venv-sae) | 3.12.15 (system python is 3.14, too new for some deps) |
| jax / jaxlib / jax-cuda12-plugin / jax-cuda12-pjrt | 0.12.0 |
| nvidia-cudnn-cu12 / cuda-runtime-cu12 | 9.27.0.42 / 12.9.79 |
| dm-haiku / jraph / chex | 0.0.17 / 0.0.6.dev0 / 0.1.92 |
| numpy / xarray / zarr / gcsfs / h5py | 2.5.4 / 2026.2.0 / 3.4.1 / 2026.10.1 / 3.16.0 |
| gdm-xarray-jax / dinosaur-dycore | 0.1.1 / 1.2.1 |
| weathernext (GraphCast repo) | 0.3.1.dev0 @ `f2f2c51` (2026-09-04) |
| physmetrics-weather | 0.1.0 @ `3203f27` (2026-07-31), pyshtools 4.14.1 |
| graphcast-interpretability (MacMillan) | `470e1b9` (2026-01-01), torch 2.11.0+cu128 in `.venv-sae` |
| intermediate-decoding (Bey) | `b68845e` (2026-10-16); conda env: torch 2.7.1 (CUDA 12.9, GPU works), jax 0.8.1, xarray 2025.12.0, cdo 2.4.4; micromamba 2.9.0 |

Notes on the repos:
- **`google-deepmind/graphcast` is now the WeatherNext repo.** GraphCast lives in
  `weathernext/weathernext1_graph/graphcast.py`, and shared code is in `weathernext/utils/`
  (the processor is `weathernext/utils/legacy/deep_typed_graph_net.py`). Import it as
  `from weathernext.weathernext1_graph import graphcast`, not `import graphcast`.
- **MacMillan's requirements pin jax 0.7.0 and a private SSH fork of graphcast.** I didn't follow the
  pins. Their repo is SAE training (torch) on activations saved as `.npy`, one file per layer per
  timestep, plus a Colab demo. So it's installed `--no-deps` into the torch env. Activation
  extraction is our own `dump_processor.py`, which writes the same `.npy` layout their
  `NPYLayerActivationStream` reads (`[N, 512]`).
- **intermediate-decoding is analysis-only** (decoding of published latents, plus cdo). It installs
  graphcast v0.2 `--no-deps` just for the icosahedral mesh. I built its conda env as its
  `install_env.sh` does, but with micromamba: there's no conda, no `bzip2` and no sudo here.
- The GraphCast_small checkpoint's description string says "37 pressure levels". Its
  `task_config` actually uses the 13 WB13 levels (50…1000 hPa). This is a quirk of DeepMind's metadata.

## Commands that worked

From Windows: `wsl -d Ubuntu`, then:

```bash
# 1. env + JAX with Blackwell support (CUDA 12.9 wheels)
curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/graphcast-interp && cd ~/graphcast-interp
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install "jax[cuda12]"
python -c "import jax; print(jax.devices())"        # [CudaDevice(id=0)]
export XLA_PYTHON_CLIENT_PREALLOCATE=false         # see "Gotchas"

# 2. repos
mkdir -p repos && cd repos
git clone https://github.com/google-deepmind/graphcast.git
git clone https://github.com/theodoremacmillan/graphcast-interpretability.git
git clone https://github.com/MatthiasBey/intermediate-decoding.git
git clone https://github.com/Emmakast/PhysMetrics.Weather.git
cd ..
uv pip install -e repos/graphcast                  # -> weathernext 0.3.1.dev0
uv pip install -e repos/PhysMetrics.Weather gcsfs h5py

# SAE env (MacMillan)
uv venv --python 3.12 .venv-sae && source .venv-sae/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy scipy xarray zarr pandas matplotlib cartopy jupyter
uv pip install --no-deps -e repos/graphcast-interpretability
deactivate

# intermediate-decoding conda env
curl -Ls -o ~/.local/bin/micromamba https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
chmod +x ~/.local/bin/micromamba
export MAMBA_ROOT_PREFIX=~/micromamba
micromamba create -y -p envs/intermediate_decoding -f repos/intermediate-decoding/environment.yml
micromamba run -p envs/intermediate_decoding pip install --no-deps \
  "graphcast @ https://github.com/google-deepmind/graphcast/archive/refs/tags/v0.2.zip"

# 3-5. data, one step, activation dump (JAX env)
source .venv/bin/activate && export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/make_era5_sample.py   # needs the checkpoint/stats in data/graphcast_bucket (below)
python scripts/run_one_step.py       # -> results/one_step.json
python scripts/dump_processor.py     # -> activations/<init>/layerNN.npy, results/dump_processor.json
```

The checkpoint and stats were copied from the public bucket with anonymous `gcsfs`:
`gs://dm_graphcast/graphcast/params/GraphCast_small - ERA5 1979-2015 - resolution 1.0 - pressure levels 13 - mesh 2to5 - precipitation input and output.npz`
(144 MB, saved as `data/graphcast_bucket/params/GraphCast_small.npz`), plus
`gs://dm_graphcast/graphcast/stats/{diffs_stddev_by_level,mean_by_level,stddev_by_level}.nc` and
DeepMind's 1° example `source-era5_date-2022-01-01_res-1.0_levels-13_steps-01.nc` (66 MB).

## Data: how the 2020 sample was made

The source is `gs://weatherbench2/datasets/era5/1959-2022-wb13-6h-0p25deg-chunk-1.zarr-v2`, subsampled
with a **stride of 4 in lat and lon** to get the 181×360 1° grid, with lat ascending.

I checked this against DeepMind's own 1° example on 2022-01-01T00 (using the 2023 copy of the WB13
store, which covers 2022). The **stride-4 subsample matches exactly**: max abs diff 0 for z500, t2m
and tp6h. WB2's 1° *conservative* regrid does not match (z500 RMS diff 7.9 m²/s², t2m RMS diff
0.49 K). That's the same size as GraphCast's own 6 h error, so don't use the conservative store as
GraphCast_small input. It also lacks `toa_incident_solar_radiation`.

The files cover 2020-01-01 00Z–2020-01-02 00Z (5 times) and 2020-07-01 00/06/12Z (3 times). That
gives 4 one-step examples with init times 2020-01-01T06, T12, T18 and 2020-07-01T06. About 2 GB was
transferred and 176 MB is stored.

## Step 4: one 6-hour step on the GPU

`scripts/run_one_step.py`. Normalisation → bf16 cast → GraphCast, one step, jitted. The
autoregressive wrapper isn't used, because a single step doesn't need it.

| Metric | Value |
|---|---|
| First call (trace + XLA compile + run) | 14.4 s |
| Steady-state time per 6 h step | **72 ms** (median of 5, all 4 inits: 71.6–73.1 ms) |
| Peak JAX device memory (`peak_bytes_in_use`) | **1.16 GB** (1,157,628,160 B) |
| nvidia-smi whole-GPU used | 1.93 GB desktop baseline → 4.45 GB max (includes CUDA context + cuDNN/cuBLAS workspaces) |
| 6 h RMSE vs ERA5 (lat-weighted), sanity check | z500 20–31 m²/s², t850 0.39–0.52 K, t2m 0.51–0.56 K, u250 1.26–1.67 m/s |

**Verdict:** GraphCast_small uses less than a tenth of the 16 GB, so there's plenty of room for
batching or for backprop-based attribution later.

## Step 5: processor embeddings, one step, fp16

`scripts/dump_processor.py` wraps `DeepTypedGraphNet._process` and `._process_step`, keeping only
the module whose name is exactly `mesh_gnn`. Matching with `endswith("mesh_gnn")` would also catch
`grid2mesh_gnn` (I hit this bug). The wrapper records mesh-node features and returns them from the
jitted function.

- `layer00.npy` is the processor input, i.e. the grid2mesh encoder output.
- `layer01..layer16.npy` are the mesh nodes after message-passing step *k*, with the residual added.
  `layer16` is what mesh2grid decodes.
- Each file is `[10242 mesh nodes, 512]` float16. GraphCast_small's mesh is 2to5, so the finest
  icosahedral level has 10,242 nodes.
- The model computes in bf16. bf16 → fp16 was **lossless here**: max |x| is 24.25, there are no
  non-finite values, and the max relative error is ≤ 2e-9. Watch for this at 0.25°: fp16 overflows
  above 65504.
- Capturing all 17 tensors doesn't change step time (73 ms) and raises the JAX peak to 1.43 GB.
  Writing them with `np.save` takes 0.61 s.

| Size | Bytes |
|---|---|
| **Per layer per step** | **10,487,936 B on disk** (10,487,808 B data + 128 B .npy header) ≈ 10.49 MB |
| All 17 tensors, one step | 178,294,912 B ≈ 178 MB |

## Disk projection: 2 years of 6-hourly steps

2 years (2020–2021) = 731 days × 4 = **2,924 steps**.

| What | Size |
|---|---|
| 1 layer, GraphCast_small | 2,924 × 10.49 MB = **30.7 GB** (28.6 GiB) |
| 16 layers, GraphCast_small | **491 GB** (457 GiB) |
| 17 incl. processor input | 521 GB |
| For reference, full GraphCast 0.25° (mesh 2to6, 40,962 nodes): per layer per step | 41.9 MB |
| Full GraphCast, 1 layer × 2 years | 123 GB |
| Full GraphCast, 16 layers × 2 years | 1.96 TB |

What constrains this:
- **Physical disk.** WSL's `df` shows 941 GB free, but that's the sparse VHDX limit. The real cap is
  free space on C:, about 668 GB. All 16 layers for 2 years (491 GB) would fit, with roughly
  170 GB left over. A few chosen layers (e.g. 4, 8, 12, 16 → 123 GB) are the comfortable option.
- **ERA5 transfer is larger than the activations.** The stride-4 route reads full 0.25° chunks, which
  is 238.6 MB compressed per 6 h time for all GraphCast variables. Two years is about 2,926 times,
  so **~700 GB downloaded**. Stored at 1° it's about 22 MB per time, ~64 GB. This is past the
  50 GB limit, so it needs Charlie's go-ahead. Streaming (fetch, subsample, run, drop the 0.25°
  data) keeps local disk at ~64 GB or less.
- **Wall time.** At 0.07 s compute + 0.6 s write per step, the run is ~35 min for 2 years. The
  ERA5 download will dominate.

## Gotchas

- **Turn off XLA preallocation in WSL.** XLA's default 75% preallocation of 12.8 GB fails under
  WSL with `CUDA_ERROR_OUT_OF_MEMORY` (Windows holds ~1.9 GB for the desktop). JAX falls back and
  still runs, but set `XLA_PYTHON_CLIENT_PREALLOCATE=false`. That also makes `peak_bytes_in_use`
  meaningful.
- **Open the WB2 zarrs with an fsspec mapper.** zarr 3 + xarray needs
  `xr.open_zarr(gcsfs.GCSFileSystem(token="anon").get_mapper(path), zarr_format=2)`.
  `1959-2022-6h-360x181_equiangular_with_poles_conservative.zarr` is listed but empty. The live
  1° store is `1959-2023_01_10-6h-360x181_...`.
- **`h5py` isn't pulled in by weathernext.** It's needed to write netCDF via h5netcdf.
- **WSL only sees 31 GB of RAM.** If SAE training wants to page whole layers into memory, raise the
  limit with `%UserProfile%\.wslconfig` → `[wsl2] memory=56GB`.

## January 2020 run (2026-10-24)

The first real batch of activations: **layers 4, 8, 12 and 16 for every 6 h init time in January
2020**. That's 124 inits, from 2020-01-01T00 to 2020-01-31T18.

```bash
python scripts/fetch_era5_month.py 2020-01   # streams WB2 0.25°, keeps 1° stride-4; resumable
python scripts/dump_month.py 2020-01         # default layers 4,8,12,16; resumable
```

- **ERA5:** 126 times (2019-12-31T18 to 2020-02-01T00). About **30 GB streamed** at ~7.5 MB/s, i.e.
  ~30 s per time and ~63 min total, with 8 threads. **2.6 GB kept** in `data/era5_1deg_stream/`,
  one netCDF per time plus `static.nc`. Bandwidth is the bottleneck. At this rate a year is
  ~12 h of download and 2 years ~26 h.
- **Activations:** `activations/2020-01/layer00LL_YYYY-MM-DDTHH.npy`, `[10242, 512]` float16. That's
  496 files, **5.20 GB**, exactly 124 × 4 × 10,487,936 B. The names follow MacMillan's
  `NPYLayerActivationStream` glob (`layer_prefix="layer0012_"`).
- **Time per init:** load 0.15 s + GPU step 0.075 s + save 0.08 s (medians). The whole month
  dumps in under a minute once the data is there. Peak JAX memory is 1.21 GB.
- **Checks:**
  - Every init has all 4 layers.
  - 0 non-fp16-finite values; max |x| ranges from 22.9 to 24.3.
  - 6 h z500 RMSE: median 24.3, range 18.1–31.6 m²/s².
  - 2020-01-01T06 gives 31.13 on this path vs 31.12 on the week-1 sample files, so the
    streaming path matches.
- **Log:** `results/dump_2020-01.jsonl`, one line per init with load/step/save timings,
  z500 RMSE, max |x| and the non-finite count.

## First SAE: layer 12, January 2020 (pipeline check)

```bash
source .venv-sae/bin/activate
python scripts/train_sae.py 12 2020-01 100e6     # -> sae/2020-01_layer0012_k32_lat4096/
python scripts/check_sae.py ~/graphcast-interp/sae/2020-01_layer0012_k32_lat4096
```

- **Code:** graphcast-interpretability's `SAE`, `NPYLayerActivationStream`, dead-latent tracking
  and decoder-gradient projection/renorm. Their repo has no training loop, so `train_sae.py`
  supplies one: Adam on MSE(recon, x_norm) + α·AuxK.
- **Hyperparameters:** taken from their published config for
  `theodoremacmillan/sae-graphcast-k32-lat4096-lay08`: latent 4096, k 32, k_aux 512, batch 8192,
  lr 3e-4, α = 1/32, 1000 steps per epoch. Their checkpoint itself is for the full 0.25° GraphCast
  (40,962 nodes) and can't be reused on GraphCast_small. Their layer names say
  `mesh_gnn_post_res_nodes`, i.e. post-residual mesh nodes, the same thing our layer *k* is.
  Their 0- vs 1-based layer indexing isn't stated.
- **Data:** layer 12, inits 2020-01-01 to 01-27 for training (108 steps, 1.1M node vectors) and
  01-28 to 01-31 held out (16 steps, 164k vectors).
- **Run:** 100M tokens (~91 passes, 19.5k steps) in **183 s** on the 5080, using their `[N, 512]`
  stream with 8 workers. The SAE checkpoint is 16.8 MB.
- **Result:** held-out FVU 0.143 at 13M tokens → 0.127 at 51M → **0.124 at 100M**, which is
  flat. Train FVU is ~0.10, a small gap for this little data. **0 dead latents at the end**
  (AuxK switched on briefly, at most 1 dead), and all 4096 latents fire on held-out data. Firing
  density has median 0.44%, 17 latents fire on >10% of nodes, and 1 fires on <0.01%.
- **Loading:** the checkpoint loads `strict=True` the way their demo notebook does
  (`SAE(...)` + `load_state_dict(ckpt["model_state"])`). Their `load_sae_params_from_torch`
  turns it into JAX arrays for splicing into GraphCast. That needs `jax` next to torch, so CPU
  `jax==0.12.0` was added to `.venv-sae`.
- **Mesh coordinates:** `data/mesh_latlon_mesh5.npy` holds lat/lon for the 10,242 rows of every
  activation file, from `scripts/mesh_coords.py` in the JAX env. It's needed to map features.

What this does **not** show: that any feature is physical. One month of one winter is far too
little for that, and MacMillan used 40 years. The next step for meaning is mapping top features
against the fields (z500, jets, fronts).

## Feature maps: layer-12 SAE vs z500, 250 hPa jet and latitude (January 2020)

```bash
source .venv-sae/bin/activate     # h5netcdf + h5py added to read the ERA5 files
python scripts/feature_fields.py ~/graphcast-interp/sae/2020-01_layer0012_k32_lat4096
python scripts/plot_features.py  ~/graphcast-interp/sae/2020-01_layer0012_k32_lat4096 277 1690 3821 364
```

**Method**
- The SAE codes are computed for all 124 inits × 10,242 nodes.
- z500 (gpm) and |V250| are sampled at each node from the nearest 1° point, at the init time.
- Per feature, two correlations are computed:
  - **raw:** over all nodes and times. This mostly measures *where* a feature fires.
  - **anomaly:** each node's January mean is removed from both activation and field. This
    measures whether the feature follows the weather at a fixed place.
- The null shuffles whole global snapshots in time 20× and records the max |anomaly corr|
  over all 4096 features: **z500 ≤ 0.034, |V250| ≤ 0.021**. Against that, **525 features beat
  the z500 null and 999 beat the |V250| null**.
- Outputs are in `sae/.../fields_2020-01/`: `summary.json`, `feature_stats.npz`, sparse
  `codes.npz` and `fields_on_mesh.npz`. Maps are in `figures/2020-01_layer0012_k32_lat4096/`.

| Feature | Density | Anom. corr z500 | Anom. corr \|V250\| | Raw corr \|lat\| | What the map shows |
|---|---|---|---|---|---|
| 277 | 7.6% | −0.08 | **+0.32** | 0.00 | **NH jet core.** At 2020-01-08T00 it lies inside the 40 m/s isotach along the Atlantic and Asian–Pacific jets, strongest at the jet maxima. The month-mean is a band at 20–60°N, peaking over N Africa/Middle East and Japan. It barely fires on the SH summer jet. |
| 1690 | 6.4% | **+0.34** | −0.03 | +0.19 | **SH high-z500 / ridge.** It fires in SH mid–high latitudes where z500 is high for that location. The month-mean has blobs in the S Pacific, S Atlantic and S Indian Ocean. |
| 3821 | 16.4% | **−0.37** | −0.20 | +0.39 | **NH poleward side of the jet / low z500.** It fires north of the jet, strongest in deep lows and troughs. The month-mean covers the Arctic and N Pacific. |
| 364 | 14.7% | −0.26 | −0.22 | **+0.51** | **SH polar cap.** Mostly a latitude band (60–90°S); the weather dependence is weaker. |

**Reading:**
- The features are **hemisphere-specific**. The jet feature is NH-only, and the ridge and
  polar-cap features are SH-only. With only January, hemisphere and season can't be told apart:
  NH winter and SH summer coincide. More months would settle it.
- Feature 277 is a clean first answer for angle 2's "jets": a single SAE latent at layer 12 tracks
  the NH upper-level jet core, at r = 0.32 against a null of 0.02.
- **Not yet shown:** fronts and blocking (2020-01 has no labelled blocks to compare against).
  Also not shown: whether 277 is causal. Ablating or steering it inside GraphCast with
  `load_sae_params_from_torch` is the next test.
- Caveats:
  - The correlations are pooled across the globe, so a localised feature's |r| understates its
    local fit.
  - 6-hourly samples are strongly autocorrelated. The shuffle null handles significance, but
    effect sizes come from one month.
  - Cartopy fetched Natural Earth coastlines on first use (small public download).

## Intervention: editing SAE feature 277 inside GraphCast_small (January 2020)

```bash
source .venv-sae/bin/activate && python scripts/export_sae.py ~/graphcast-interp/sae/2020-01_layer0012_k32_lat4096
source .venv/bin/activate     && python scripts/intervene.py  ~/graphcast-interp/sae/2020-01_layer0012_k32_lat4096 277
source .venv-sae/bin/activate && python scripts/plot_intervention.py 277
```

**Method**
- `intervene.py` wraps processor step 12, re-implements the SAE in JAX, and edits one feature
  in an **error-preserving** way: x′ = x + ‖x − x̄‖·(α·c − c)·D. Only that feature moves; the
  SAE's reconstruction error stays in the model. The rest of GraphCast is untouched.
- Each condition is one 6 h step from every init in January (124).
- Δ is measured against the hooked α = 1 run, which is the same compiled program.
- Conditions: α ∈ {0, 0.5, 2, 4} for feature 277; 10 control features with density 3.8–11% and
  |anomaly corr| < 0.03 with z500 and |V250|, each at α ∈ {0, 4}; and "recon", which replaces
  layer 12 with the SAE reconstruction.
- Total: 26 conditions × 124 inits in 310 s.

**Checks**
- **The JAX SAE is exact:** on the saved activations it gives the same top-32 set as torch on
  100% of nodes.
- **Live activations differ slightly.** On live activations the set match is 71% (feature-277
  activation corr 0.9999). The hooked program rounds bf16 slightly differently from the dump
  program, which flips near-ties at the 32nd slot.
- **The no-op isn't bit-identical:** α = 1 vs the unhooked model gives RMS 0.067 m/s in u250
  (max 0.5 m/s), from the same bf16 rounding. The effects below are 100× larger.
- **Stable:** two runs agreed to 0.001 m/s.

**Results** (cos-lat-weighted mean Δ|V250| after 6 h, m/s, averaged over 124 inits)

| Condition | NH jet (≥40 m/s, ≥15°N) | NH jet where 277 fires | SH jet | Elsewhere | RMS Δz500 (gpm) |
|---|---|---|---|---|---|
| 277 × 0 (ablate) | **−3.62** | **−6.05** (all 124 inits < 0; −4.3 to −8.0) | −0.01 | −0.02 | 2.35 |
| 277 × 0.5 | −1.82 | −3.03 | −0.01 | −0.01 | 1.19 |
| 277 × 2 | +3.67 | +6.12 | +0.01 | +0.02 | 2.40 |
| 277 × 4 | +10.84 | **+18.02** (all 124 > 0; +13.2 to +22.7) | +0.04 | +0.07 | 6.99 |
| 10 controls × 0 | \|Δ\| ≤ 0.005 | ≤ 0.005 | ≤ 0.03 | ≤ 0.01 | 0.15–0.27 |
| 10 controls × 4 | ≤ 0.017 | ≤ 0.016 | ≤ 0.25 (one feature, 437) | ≤ 0.05 | 0.15–0.90 |
| recon (SAE replaces layer) | −0.93 | −0.80 | −0.83 | −0.31 | 3.23 |

**Reading**
- **Feature 277 is a causal, linear "NH jet speed" direction at layer 12.**
  - The response is linear in α − 1: ×4 gives 10.84 ≈ 3 × 3.62.
  - It's confined to where the feature fires: 53% of the NH ≥ 40 m/s area. There's no effect
    on the SH jet or anywhere else.
  - The control features don't move the jet at all, including at larger edit norms (×4
    controls, 0.15–0.46, vs 277 × 0 at 0.23).
- In the maps, the ablation weakens both the Atlantic and Asian–Pacific jet cores along their
  whole length. The month-mean is strongest over N Africa–Middle East–Japan, which is the
  subtropical jet.
- **Error-preserving edits matter.** Swapping in the SAE reconstruction itself (dropping its
  12% unexplained variance) slows *both* hemispheres' jets by ~0.9 m/s and costs 3.2 gpm of z500.
- **Open:**
  - Whether the edited state stays physically balanced: the z500 response (2.3 gpm RMS at × 0)
    should be geostrophically consistent with the wind change. This ties into angle 1 and
    PhysMetrics.
  - Whether the effect persists or decays over a multi-step rollout.
  - Whether it holds outside January, in other layers, and in the full 0.25° model.

Outputs: `results/intervene_277.jsonl` (per init × condition), `results/intervene_277_maps.npz`,
`figures/intervene_277/{maps,dose_response}.png`.

## Feature 277 edits: geostrophic balance and persistence over 5-day rollouts

```bash
source .venv/bin/activate     && python scripts/rollout_balance.py ~/graphcast-interp/sae/2020-01_layer0012_k32_lat4096 277 74 20
source .venv-sae/bin/activate && python scripts/plot_rollout.py 277
```

**Refactor:** the splice now lives in `scripts/sae_splice.py`, shared by `intervene.py` and
`rollout_balance.py`. The intervene checks reproduced exactly after the move. `gc_common.py`
gained `stream_window` and `one_step_split`.

**Setup**
- Autoregressive rollouts of 20 steps (120 h) from 00Z on 2020-01-01, 03, …, 25 (13 inits).
- Each step's prediction is written back into the ERA5 window, so the next step's inputs are
  the model's own. Forcings (TOA radiation) and derived inputs come from ERA5 and the time stamp,
  as in operational use.
- Conditions:
  - unedited (`base`)
  - 277 ×0 at the first step only (`pulse_x0`)
  - 277 ×4 at the first step only (`pulse_x4`)
  - 277 ×0 at every step (`sust_x0`)
  - control feature 74 ×4 at the first step only (edit norm 0.46, twice 277 ×0's)
- **Balance metric** at 250 hPa, 20–70°N, comparing ΔV with the geostrophic wind of ΔΦ
  (Vg = k × ∇Φ / f): corr(ΔV, ΔVg), and ageostrophic fraction |ΔV − ΔVg|² / |ΔV|²
  (cos-lat weighted).
- **Reference:** the same metrics on natural anomalies, i.e. the unedited forecast and ERA5, each
  minus the January ERA5 mean. Those give corr ≈ 0.90–0.91 and ageostrophic fraction ≈ 0.18–0.21
  at every lead.
- Runtime: 13 × 5 × 20 steps in 194 s.

**Results** (means over 13 inits)

| Lead | Pulse ×0: Δ NH jet (m/s) | Pulse ×0: corr / ageo | Sustained ×0: Δ NH jet | Sustained ×0: corr / ageo | Pulse ×4: Δ NH jet | Control ×4: Δ NH jet |
|---|---|---|---|---|---|---|
| 6 h | −3.66 | **−0.07 / 1.14** | −3.66 | −0.07 / 1.14 | +10.94 | −0.01 |
| 12 h | −2.29 | 0.61 / 0.65 | −4.51 | 0.53 / 0.72 | +7.69 | −0.01 |
| 24 h | −1.54 | 0.72 / 0.54 | −5.26 | 0.75 / 0.45 | +3.42 | −0.02 |
| 48 h | −1.11 | 0.76 / 0.48 | −6.71 | 0.83 / 0.32 | +1.27 | −0.04 |
| 72 h | −1.02 | 0.79 / 0.41 | −8.10 | 0.86 / 0.26 | +0.07 | −0.03 |
| 120 h | **−1.34** (13/13 inits < 0) | 0.85 / 0.31 | **−10.78** (13/13 < 0) | 0.90 / 0.21 | −1.63 | −0.05 |

The SH jet changes by ≤ 0.17 m/s in every condition.

| z500 RMSE vs ERA5 at 120 h (gpm) | Value |
|---|---|
| base | 28.96 |
| pulse ×0 | 32.32 |
| sustained ×0 | 47.93 |
| pulse ×4 | 40.01 |
| control | 28.92 |

**Reading**
- **The edit is not balanced when it's made.** At +6 h the wind change has essentially no
  geostrophic counterpart in the geopotential (corr −0.07). Natural anomalies sit at 0.9. So
  feature 277's decoder direction moves the 250 hPa wind directly, without the mass field.
- **GraphCast then performs something like geostrophic adjustment.**
  - One further step takes corr from −0.07 to 0.61.
  - The ageostrophic fraction falls from 1.14 to 0.65 in one step and to ~0.3 by 120 h, close
    to the natural 0.2.
  - Sustained ablation, where the jet keeps being pushed, ends up the most balanced
    (0.90 / 0.21), the same as real anomalies.
- **Persistence:**
  - A single pulse mostly decays within a day: −3.7 → −1.5 m/s by 24 h. A balanced remnant
    of about −1 to −1.3 m/s then persists to 120 h, negative in all 13 inits.
  - The ×4 pulse decays faster and crosses zero around 72 h. In absolute terms it's larger and
    more unbalanced, so more of it is shed.
  - Sustained ablation accumulates roughly linearly, to −10.8 m/s at 5 days.
  - This fits the classical adjustment picture: the unbalanced part of a jet perturbation
    disperses, and the balanced part stays.
- **Chaos:** by 120 h the pointwise differences are synoptic-scale and wave-like (see maps). The
  pulse's RMS Δz500 grows to 15 gpm while its mean jet effect stays at −1.3 m/s. The control
  pulse grows too, but only to 2.4 gpm.
- **Skill:** the 277 edits worsen z500 RMSE; the control doesn't. So 277 isn't a free knob.
  Removing it makes the forecast worse, as expected if it encodes real jet information.
- **For angle 1 (where drift enters):** an SAE-feature edit at layer 12 can inject an imbalanced
  state that later steps partly repair. That's a concrete handle for asking whether GraphCast's
  own mass/water drift is introduced by specific processor directions, or repaired by them.
  PhysMetrics' own balance and conservation metrics on these rollouts would be the next check.
- **Caveats:**
  - The balance diagnostic uses 1° centred differences, so small-scale noise inflates the
    natural-anomaly ageostrophic fraction a little. The edit Δ is jet-scale.
  - The study region is fixed (20–70°N).
  - 13 inits from one month.

Outputs: `results/rollout_277.jsonl` (init × condition × lead), `results/rollout_277_maps.npz`,
`figures/rollout_277/{lead_time,maps}.png`.

## PhysMetrics conservation metrics on base and 277-edited rollouts

```bash
source .venv/bin/activate
python scripts/rollout_physmetrics.py ~/graphcast-interp/sae/2020-01_layer0012_k32_lat4096 277 74 20   # 318 s
python scripts/summ_physmetrics.py 277      # -> results/physmetrics_277_summary.json
python scripts/plot_physmetrics.py 277      # -> figures/rollout_277/physmetrics_conservation.png
```

**Method**
- Same 13 inits × 5 conditions × 20 steps as the balance study, plus the ERA5 truth over each
  window. The rollout loop is now `gc_common.rollout`; `rollout_balance.py` still has its own
  copy of the same loop.
- At every lead, `physmetrics_weather.physics_metrics` gives:
  - global dry-air mass, water mass and total energy (`compute_conservation_scalars`), and
  - 500 hPa geostrophic and 500/850 hPa hydrostatic imbalance RMSE.
- Surface pressure comes from MSL + orography via its `derive_surface_pressure`. That's what its
  pipeline does for any model without surface pressure, GraphCast included. So **dry-mass
  drift here is drift in the MSL-derived pressure**, not a true surface-pressure budget.
- Drift (%/day) follows its pipeline: the linear slope over leads 6–120 h divided by the
  first-lead value. Differences vs base are paired by init. "±" is the s.e. over 13 inits.

**Unedited GraphCast_small vs ERA5 (the drift itself)**

| | First step (0 → 6 h) | 6 → 120 h | Drift %/day (6–120 h) |
|---|---|---|---|
| Dry mass, ERA5 | −0.001% | +0.002% | +0.0002 ± 0.0004 |
| Dry mass, GraphCast | −0.003% | **+0.017%** | **+0.0038 ± 0.0014** (above ERA5 in 11/13) |
| Water, ERA5 | +0.11% | −0.17% | −0.001 ± 0.070 |
| Water, GraphCast | **−0.11%** (10/13 < 0) | −0.20% | +0.021 ± 0.074 |
| Energy, ERA5 | −0.009% | +0.014% | +0.0014 ± 0.0028 |
| Energy, GraphCast | −0.011% | **−0.014%** | −0.0032 ± 0.0024 (below ERA5 in 11/13) |

- **Dry mass and energy drift slowly and steadily.** Dry mass gains ≈ 0.004%/day relative to
  ERA5; energy loses ≈ 0.005%/day.
- **Water is different: the deficit is set up in the first 12 h.** It's ≈ 0.3% below ERA5 by
  12 h and then roughly parallel (see plot). So for water, "where the drift enters" is a spin-up
  question about the first one or two steps, not a per-step leak.
- Both model and ERA5 curves zig-zag with a 12 h period. That's partly real (semidiurnal tide in
  MSL) and partly GraphCast's two-input-step cycle; not separated here.

**Effect of the edits**

| Condition | Dry-mass drift, diff vs base (%/day) | Water drift, diff vs base | Water at +6 h vs base | Water at +120 h vs analysis | Energy drift, diff vs base |
|---|---|---|---|---|---|
| base | — | — | — | −0.31% | — |
| 277 × 0, first step | +0.0001 ± 0.0002 (n.s.) | −0.004 ± 0.008 (n.s.) | **+0.21%** | **−0.10%** | −0.0008 ± 0.0002 |
| 277 × 4, first step | −0.0008 ± 0.0005 | +0.034 ± 0.013 | **−0.54%** | −0.68% | +0.0028 ± 0.0006 (13/13) |
| 277 × 0, every step | **−0.0090 ± 0.0006** (13/13) | **+0.298 ± 0.018** (13/13) | +0.21% | **+1.38%** | +0.0017 ± 0.0005 |
| control 74 × 4, first step | +0.0001 ± 0.0001 (n.s.) | +0.029 ± 0.003 (13/13) | −0.14% | −0.24% | −0.0002 ± 0.0002 (n.s.) |

PhysMetrics' 500 hPa geostrophic RMSE agrees with the balance study.
- At 6 h, the edits raise the imbalance: base 4.40 m/s, 277 × 0 4.57, 277 × 4 5.31, control
  4.40.
- By 12 h it's back at base level (×0: 4.20 vs 4.21).
- Unedited GraphCast_small gets steadily *more* geostrophic than ERA5 with lead: 4.60 → 3.86
  m/s, while ERA5 stays at ~4.5. That's the smoothing signature.
- Hydrostatic RMSE barely responds to any edit (±2 on ~200 m²/s²).

**Reading**
- **A one-off 277 edit doesn't change the steady dry-mass drift.** The model's own adjustment
  absorbs it. **Suppressing 277 at every step does:** it reverses dry-mass drift (+0.004 →
  −0.005 %/day) and adds water at +0.3 %/day.
- **Feature 277's decoder direction carries a global-moisture component that's linear in α.**
  Water at +6 h shifts +0.21% (×0) and −0.54% (×4), i.e. about −0.18% per unit of α − 1. The
  pulse offsets persist for 5 days.
  - **[Superseded: a coincidence of global totals, see "Where the water changes" below.]** Ablating 277 once **removes about two-thirds of GraphCast_small's first-12-h water
    deficit** (−0.31% → −0.10% at 120 h; ERA5 −0.06%). Amplifying it makes the deficit worse.
  - The control moves water too (−0.14% at ×4, about a quarter of 277's per-unit effect), so
    edits aren't moisture-neutral in general. But 277's effect is larger and has a consistent
    sign with α.
- **Hypothesis for angle 1 (tested below: not supported):** part of GraphCast_small's initial water
  spin-down passes through the jet direction at layer 12. To test it:
  - Map *where* the water changes under the 277 edit (jet entrance/exit regions? tropics?).
  - Repeat with other layers and other high-moisture-loading features.
  - Check whether the per-unit water loading is specific to jet-related features or tracks
    edit norm.
- **Caveats:**
  - 13 inits from one month.
  - Dry mass rests on MSL-derived surface pressure.
  - Water s.e. is large in absolute drift (natural variability ±0.07 %/day), but the paired
    differences are tight.

Outputs: `results/physmetrics_277.jsonl` (init × condition × lead), `results/physmetrics_277_summary.json`,
`figures/rollout_277/physmetrics_conservation.png`.

## Where the water changes: the 277 edit vs GraphCast's own water error

```bash
source .venv/bin/activate     && python scripts/water_maps.py ~/graphcast-interp/sae/2020-01_layer0012_k32_lat4096 277 74 4   # 52 s
source .venv/bin/activate     && python scripts/summ_water.py 277
source .venv-sae/bin/activate && python scripts/plot_water.py 277 12
```

**Method**
- 4-step rollouts (to +24 h) from the same 13 inits under base, 277 × 0, 277 × 4 and
  control 74 × 4, each edited at the first step only.
- TCWV (kg/m²) comes from physmetrics' `_compute_tcwv` with MSL-derived surface pressure, the
  same water quantity as in the drift section.
- **Region budgets:** each change is area-integrated over the tropics (|lat| < 20), NH
  extratropics, SH extratropics, and inside/outside the 277 footprint. The footprint is where
  the SAE fires at step 1, computed from the saved layer-12 activations and mapped to the grid
  by nearest mesh node. It covers 7.9% of the globe.

| +12 h, % of global water (± s.e.) | Global | Tropics | NH extratropics | SH extratropics | Inside 277 footprint | Outside |
|---|---|---|---|---|---|---|
| GraphCast − ERA5 (its own error) | −0.40 ± 0.02 | −0.14 | −0.10 | −0.16 | **−0.03** | **−0.37** |
| 277 × 0 − unedited | +0.22 ± 0.01 | −0.01 | +0.23 | −0.00 | **+0.20** | +0.02 |
| 277 × 4 − unedited | −0.55 ± 0.02 | +0.02 | −0.58 | +0.01 | −0.50 | −0.06 |
| control × 4 − unedited | −0.06 ± 0.01 | −0.06 | −0.00 | −0.00 | −0.00 | −0.06 |

Pattern correlation between the edit's ΔTCWV and the model's error: **−0.03 globally**,
+0.02 in the tropics and −0.13 in the NH extratropics (+6 h to +24 h are the same).

**Reading: the spin-down hypothesis is not supported.**
- **GraphCast_small's early water deficit is everywhere.** It's grid-scale and noisy, mostly in
  the tropics and a broad 20–60°S band, and 93% of it lies outside the 277 footprint.
- **The 277 edit changes water almost only inside its own footprint.** That's a smooth band at
  20–35°N under the subtropical jet, from N Africa through the Middle East and S Asia to the W
  Pacific: weaker jet → moister band; stronger → drier.
- So the previous section's "ablating 277 removes two-thirds of the water deficit" is a
  coincidence of global totals. The edit **adds** water in one place; the deficit is somewhere
  else. It doesn't **repair** anything.
- **What survives:**
  - Feature 277's direction carries a coupled jet + subtropical-moisture signal. Speed and
    moisture move together, linearly in α.
  - Its water change is confined to the jet's footprint and persists for days.
  - Whether that coupling is physical (jet strength ↔ subtropical moisture transport) or an
    artefact of the SAE direction is open.
- **For angle 1:** the water deficit is not localised to the jet. Finding where it enters needs
  a different handle, e.g. tropical / SH features, or comparing the 6 h tendency of q directly
  with ERA5 by region and level, rather than this jet feature.
- The control's water change is tropical and fades by 24 h.

Outputs: `results/water_277.jsonl` (init × field × lead, regional kg), `results/water_277_maps.npz`,
`figures/rollout_277/water_maps_12h.png`.

## Where GraphCast_small's first-step water deficit enters

```bash
source .venv/bin/activate     && python scripts/water_deficit.py 2020-01     # 124 one-step forecasts, 161 s
source .venv/bin/activate     && python scripts/summ_deficit.py 2020-01
source .venv-sae/bin/activate && python scripts/plot_deficit.py 2020-01      # figures/water_deficit_2020-01.png
source .venv-sae/bin/activate && python scripts/probe_deficit.py ~/graphcast-interp/sae/2020-01_layer0012_k32_lat4096
source .venv/bin/activate     && python scripts/stepwise_water.py 277
```

**Budget**
- Every 6-hourly init in January (124) runs one unedited step from ERA5.
- The +6 h TCWV error vs ERA5 is split *exactly* into a per-level humidity term,
  W_k(ps_ERA5)·(q_pred − q_ERA5), and a surface-pressure term,
  Σ_k (W_k(ps_pred) − W_k(ps_ERA5))·q_pred. W_k are physmetrics' column weights and ps comes
  from MSL; the split is checked to 1e-4 kg/m².

| +6 h error, % of global water (± s.e., n = 124) | Global | Tropics | NH extratropics | SH extratropics | Land | Ocean |
|---|---|---|---|---|---|---|
| Total | **−0.290 ± 0.008** | −0.077 | −0.078 | −0.134 | −0.063 | **−0.227** |
| Humidity term | −0.278 | −0.069 | −0.077 | −0.132 | −0.064 | −0.215 |
| Surface-pressure term | −0.011 | −0.008 | −0.001 | −0.003 | +0.001 | −0.012 |

**Humidity term by level (global):**

| Level | Share of the error |
|---|---|
| 850 hPa | **−0.104 (36%)** |
| 925 hPa | −0.064 (22%) |
| 700 hPa | −0.031 |
| 1000 hPa | −0.025 |
| 500 hPa | −0.021 |
| 400 hPa | −0.017 |
| 600 hPa | −0.007 |
| ≤ 300 hPa | < 0.01 |

- The cross-section shows a broad low-level drying at 850–925 hPa from 40°S to 40°N, over the
  oceans, with slight moistening at 600–700 hPa near the equator (ITCZ).
- **By init hour:** 00Z/12Z −0.22%, 06Z/18Z −0.34 / −0.37%. ERA5's own 6 h global-water change
  swings with a 12 h period: +0.11% after 00Z/12Z, −0.16 / −0.07% after 06Z/18Z. GraphCast
  doesn't follow that swing.

**Every step, or only the first?** Using the unedited 5-day rollouts and their ERA5 windows
(13 inits), the model's 6 h water change minus ERA5's is:
- step 1: −0.22% (13/13)
- step 2: −0.17% (13/13)
- then alternating ±0.06–0.10% with the 12 h cycle
- **mean over +24 to +120 h: +0.005 ± 0.005% per step.**

The model stops losing water after two steps, and in rollouts it stays ~0.3–0.4% below ERA5.

**Is it represented inside the model?**
- **Linear probes** (ridge; fit Jan 1–23, λ chosen on Jan 24–27, test on Jan 28–31) from mesh-node
  embeddings to the per-node +6 h TCWV error:

| Probe input | Test R² |
|---|---|
| Input humidity at the node | 0.003 |
| Layer 4 | 0.013 |
| Layer 8 | 0.018 |
| Layer 12 | 0.022 |
| Layer 16 | 0.022 |

  Node-anomaly and 850 hPa targets are the same within 0.005.
- **SAE features (layer 12):** the best |corr| with the error is 0.045 (raw and node-anomaly).
  That's above the time-shuffle null of 0.008 (309 features beat it), but tiny; compare
  feature 277 vs the jet at 0.32. The top features (551, 3922, 608, 1823; densities 0.5–2%)
  aren't the jet/ridge features.

**Reading**
- **Where it enters:** in the first one or two steps out of an ERA5 initial state, at
  **850–925 hPa over the tropical/subtropical oceans**, both hemispheres. It's a humidity error,
  not a surface-pressure one.
- **What it is:** a **one-off relaxation of ERA5's low-level humidity onto GraphCast_small's
  own drier equilibrium** (an initialisation shock / spin-down), not a per-step leak. After
  that, the model's water budget tracks ERA5's change apart from ERA5's 12 h swing.
- **No single place in the network carries it.**
  - It's decodable at only R² ≈ 0.02 from any layer. That's a little more by layer 12–16 than
    from the input, so the bias forms gradually rather than at one layer.
  - No layer-12 SAE feature tracks it.
  - So unlike the jet, there's no feature to edit. It's a small diffuse bias under large
    per-node forecast noise. R² measures node-level variance, so a mean shift this small can be
    systematic and still undecodable per node.
- **Hypotheses to test next:**
  1. *Distribution shift:* GraphCast_small was trained on 1979–2015, and 2020's boundary layer is
     moister (water vapour rises with warming). If so, inits from an in-training year (e.g.
     2010) should show a much smaller first-step deficit. This needs ~9 GB of ERA5 transfer for
     13 inits.
  2. *ERA5's 12 h assimilation cycle:* the 06Z/18Z steps lose more, and GraphCast doesn't
     reproduce ERA5's semidiurnal global-water swing. Part of the "deficit" may be ERA5's
     analysis-increment cycle, not model error.
  3. *Intermediate decoding* (Bey et al.): decode q at 850 hPa from each processor layer to see
     at which depth the drying appears. The ridge probe suggests gradually.

Outputs: `results/water_deficit_2020-01{.jsonl,_maps.npz,_mesh.npz}`, `results/probe_deficit_2020-01.json`,
`figures/water_deficit_2020-01.png`.

## Is the water deficit a training-period mismatch? 2010 vs 2020

```bash
source .venv/bin/activate
python scripts/fetch_era5_month.py inits:2010-01-01T00,2010-01-03T00,...,2010-01-25T00   # 39 times, ~9 GB streamed, 1117 s
python scripts/water_deficit.py inits:2010-01-01T00,...,2010-01-25T00 2010-01-sel
python scripts/water_deficit.py inits:2020-01-01T00,...,2020-01-25T00 2020-01-sel
python scripts/summ_deficit.py 2010-01-sel; python scripts/summ_deficit.py 2020-01-sel
python scripts/compare_deficit.py 2010-01-sel 2020-01-sel
```

`fetch_era5_month.py` and `water_deficit.py` now also take `inits:<t1>,<t2>,...` (plus an output
label for the latter).

**Hypothesis:** GraphCast_small was trained on 1979–2015, and 2020's lower troposphere is moister,
so the first-step drying is the model pulling an out-of-distribution state back to its training
climate. **Test:** the same 13 dates (00Z on Jan 1, 3, …, 25), one in-training year (2010) and
one out-of-training year (2020).

| 13 matched dates, % of global water | 2010 | 2020 | Paired diff (2010 − 2020) |
|---|---|---|---|
| +6 h TCWV error (total) | **−0.238 ± 0.006** | **−0.220 ± 0.009** | −0.018 ± 0.011 (n.s.; 2010 more negative on 9/13) |
| Humidity term | −0.221 | −0.210 | |
| Surface-pressure term | −0.017 | −0.010 | |
| Model's own 6 h change | −0.060 | −0.106 | +0.046 ± 0.055 |
| ERA5's 6 h change | +0.177 | +0.113 | +0.064 ± 0.052 |
| Global water | 1.198e16 kg | 1.245e16 kg | 2020 is 4.0% moister |

Humidity term by level, 2010 / 2020:

| Level (hPa) | 2010 | 2020 |
|---|---|---|
| 500 | −0.029 | −0.030 |
| 600 | −0.022 | −0.022 |
| 700 | −0.047 | −0.044 |
| 850 | −0.046 | −0.043 |
| 925 | −0.034 | −0.025 |
| 1000 | −0.021 | −0.025 |

Regions are in the same proportions in both years (SH extratropics ≈ 45%, ocean ≈ 77%).

**Reading**
- **Hypothesis refuted.** The deficit is just as large in a year GraphCast_small was trained on.
  2020 being 4% moister changes nothing. So the first-step drying is not a 2016+
  distribution shift; it's a property of the model on ERA5 initial states.
- **Correction to the level picture:** on these 00Z steps the drying is spread over 400–1000 hPa,
  with 700 and 850 hPa equal. The 850 hPa dominance in the all-hours January average
  (36% at 850 hPa) comes mainly from the 06Z/18Z steps, which are also where the deficit is
  largest.
- **ERA5's own cycle now looks more important.** From 00Z, ERA5's global water *rises*
  0.11–0.18% in 6 h, while GraphCast stays roughly flat (−0.06 to −0.11%). About half to
  two-thirds of the 00Z "deficit" is ERA5's rise. From 06Z/18Z (2020, all inits) it's the
  reverse: ERA5 falls 0.07–0.16% and GraphCast falls 0.44–0.50%. Next test: whether ERA5's
  6-hourly global-water swing is physical (diurnal evaporation/precipitation) or comes from its
  12 h 4D-Var windows (analyses at 09/21 UTC). E.g. compare with ERA5's own forecast
  precipitation minus evaporation over the same steps.

Outputs: `results/water_deficit_{2010,2020}-01-sel{.jsonl,_maps.npz,_mesh.npz}`.

## Is ERA5's 6-hourly global-water swing physical? Hourly budget vs E − P

```bash
source .venv/bin/activate
python scripts/era5_water_budget.py 2020-01     # -> results/era5_water_budget_2020-01{.json,_hourly.csv}
python scripts/plot_water_budget.py 2020-01     # -> figures/era5_water_budget_2020-01.png
```

**Data:** WeatherBench 2's hourly 1.5° conservative ERA5 store
(`1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr`; ~0.4 GB for the month).
Conservative regridding preserves global integrals.
- Global total column water W (analysis, instantaneous).
- Hourly precipitation P (accumulated over the hour ending at t).
- Evaporation E = −LH/Lv from the hourly-mean surface latent heat flux.
- If W changed only physically, ΔW = E − P each hour. The residual is ERA5's analysis
  increments plus numerics.
- Sanity: the global vertically integrated moisture divergence is ~0.01%/h, and ERA5's native
  TCWV change correlates 0.95 with our 13-level TCWV change per step.

**Hourly residual by UTC hour** (% of global water per hour, 31 days):
- **10 UTC: −0.32 ± 0.02.** **22 UTC: −0.07 ± 0.02.** These are the first hours of ERA5's
  4D-Var windows (09–21 and 21–09 UTC).
- Every other hour it's +0.01 to +0.10, decaying through each window: the analysis trajectory
  gains water faster than ERA5's own forecast E − P.
- ERA5's E − P is negative almost all day (P > E, ≈ −0.12% per 6 h). Its analysis change is
  ~0 on average.

**6 h steps** (% of global water, mean ± s.e., 31 per init hour):

| Step | ERA5 analysis dW | ERA5 E − P | Residual | GraphCast change | Deficit vs analysis | Deficit vs E − P |
|---|---|---|---|---|---|---|
| 00→06Z | +0.106 | −0.086 | +0.185 | −0.113 | −0.219 | **−0.027 ± 0.013** |
| 06→12Z (contains 10 UTC) | −0.158 | −0.010 | −0.097 | **−0.500** | −0.343 | **−0.490 ± 0.013** |
| 12→18Z | +0.109 | −0.161 | +0.266 | −0.116 | −0.225 | **+0.045 ± 0.012** |
| 18→00Z (contains 22 UTC) | −0.070 | −0.215 | +0.104 | **−0.443** | −0.372 | **−0.227 ± 0.010** |
| All | −0.003 | −0.118 | +0.114 | −0.293 | −0.290 ± 0.008 | **−0.175 ± 0.020** |

**Reading**
- **ERA5's 6-hourly swing in global water is not physical.** E − P is negative in every step, but
  the analysis change alternates +0.11 / −0.16. The alternation comes entirely from the
  residual: steady analysis moistening within each window, then a reset at each window start,
  mostly at 10 UTC.
- **About 40% of GraphCast's first-step deficit is ERA5's, not GraphCast's.** Scored against
  ERA5's own physics (E − P), the deficit falls from −0.29% to −0.175%.
- **On steps with no window start (00Z, 12Z), GraphCast's water change matches ERA5's E − P**
  (−0.11 vs −0.09 / −0.16). There's no deficit there.
- **The remaining deficit is all in steps that cross a window start.** There GraphCast loses
  0.44–0.50% in 6 h: 3–6× ERA5's analysis drop and far beyond E − P.
  - *Interpretation, not yet tested:* GraphCast has time-of-day inputs and was trained on
    analysis-to-analysis transitions, so it may have learned ERA5's window-start water reset,
    and over-learned it.
  - The overshoot could mean the reset was larger in the 1979–2015 training ERA5 than in 2020.
    The hourly budget for a training year, e.g. 2010, would test that: ~0.4 GB.
- **This reframes findings 9 and 12.** The "first-step spin-down" isn't a relaxation of the
  initial state as such. It's GraphCast reproducing, and amplifying, a time-of-day-locked
  artefact of its training data. That also explains why the deficit doesn't depend on the
  year (2010 vs 2020).
- It fits the rollouts too: per-step model-minus-ERA5 changes after 24 h alternate ±0.06–0.10
  around zero with the same 12 h phase.

Outputs: `results/era5_water_budget_2020-01.json`, `results/era5_water_budget_2020-01_hourly.csv`,
`figures/era5_water_budget_2020-01.png`.

## ERA5's window-start reset across the training era (Januaries 1980–2020)

```bash
source .venv/bin/activate
for y in 1980 1990 2000 2010 2015; do python scripts/era5_water_budget.py $y-01; done    # ~0.4 GB each
python scripts/compare_budget_years.py 1980-01 1990-01 2000-01 2010-01 2015-01 2020-01  # -> figures/era5_water_budget_years.png
```

`era5_water_budget.py` now skips the GraphCast comparison when there's no
`water_deficit_<month>.jsonl`.

| January | Residual, hour ending 10 UTC | 22 UTC | Analysis dW per step: 00Z / 06Z / 12Z / 18Z | E − P: 00Z / 06Z / 12Z / 18Z |
|---|---|---|---|---|
| 1980 | +0.03 | +0.07 | +0.01 / **+0.12** / −0.06 / −0.07 | −0.08 / −0.02 / −0.19 / −0.22 |
| 1990 | −0.01 | +0.07 | +0.05 / **+0.15** / −0.03 / −0.02 | −0.02 / +0.04 / −0.13 / −0.18 |
| 2000 | **−0.31** | −0.14 | +0.14 / −0.04 / +0.08 / −0.17 | +0.05 / +0.12 / −0.07 / −0.16 |
| 2010 | **−0.47** | −0.30 | +0.23 / −0.11 / +0.19 / −0.21 | +0.04 / +0.14 / −0.07 / −0.10 |
| 2015 | **−0.36** | −0.26 | +0.19 / −0.09 / +0.15 / −0.23 | +0.01 / +0.07 / −0.10 / −0.14 |
| 2020 | **−0.32** | −0.07 | +0.10 / −0.11 / +0.10 / −0.11 | −0.09 / −0.01 / −0.16 / −0.22 |
| GraphCast_small, 2020 inits (step change) | | | **−0.11 / −0.50 / −0.12 / −0.44** | |

All values are % of global water. Residual s.e. ≈ 0.01–0.02.

**Reading**
- **ERA5's window-start reset is an era feature.** It's absent in 1980 and 1990 and present
  from 2000 (−0.31 to −0.47% in the first hour of the 09 UTC window). Its size varies by year
  and is largest in 2010. In 1980/1990, the 06→12Z analysis step is *positive* (opposite
  phase). The cause (e.g. changes in assimilated humidity observations around the satellite era)
  isn't established here.
- **GraphCast's step change = learned post-2000 window cycle + a uniform first-step offset.**
  - *Cycle:* GraphCast's peak-to-peak swing between non-window steps (00Z/12Z) and
    window-crossing steps (06Z/18Z) is **0.36%**. The post-2000 ERA5 mean (2000, 2010, 2015) is
    **0.31%**, with the same phase. The pre-2000 years have no such cycle. So GraphCast has
    learned ERA5's assimilation-window water cycle as it was after 2000.
  - *Offset:* at every init hour GraphCast's change sits **0.24–0.42% below** the post-2000
    analysis (mean **−0.30%**). No training January has an analysis step that low, so this part
    isn't copied from training-era ERA5. It's the one-off first-step drop: the rollouts showed it
    doesn't recur, with per-step model − ERA5 ≈ 0 after 24 h.
- **This revises the reading in the previous section.** "GraphCast matches E − P on 00Z/12Z steps
  and over-learns the reset" was a coincidence of these two components (offset ≈ −0.3 cancels
  the analysis' +0.1–0.2 on 00Z/12Z steps). The "about 40% of the deficit is ERA5's" number
  stands as an accounting against E − P. The mechanistic picture is: learned cycle (genuinely
  ERA5's) + uniform one-off offset (GraphCast's).
- **Next for water:**
  - What produces the uniform −0.3% offset on the first step from an ERA5 state, but not from
    the model's own state? Candidates: the input pair (t − 6 h, t) from ERA5 straddling a window
    boundary, or ERA5 analyses being moister than the model's learned state at every hour. A test
    is to run one step from inputs where only the t − 6 h state is swapped for the model's own
    6 h forecast.
  - Caveat: only Januaries. GraphCast trains on all months, and the window cycle may differ by
    season.

Outputs: `results/era5_water_budget_{1980,1990,2000,2010,2015}-01.json` (+ hourly CSVs),
`figures/era5_water_budget_years.png`.

## Where the −0.3% first-step offset comes from: input-swap test

```bash
source .venv/bin/activate
python scripts/water_input_swap.py 2020-01     # 122 steps x 4 input pairs, 203 s
python scripts/plot_input_swap.py 2020-01      # -> figures/water_input_swap_2020-01.png
```

`gc_common.py` gained `write_prediction(window, pred, k)`; `rollout` now uses it.

**Design:**
- Each 6 h step t → t+6 in January 2020 (t from Jan 1 12Z, so t − 18 h exists; 122 steps).
- One GraphCast_small step from four input pairs (earlier, later), where GC means GraphCast's
  own 6 h forecast of that time:
  - **A** (ERA5 t−6, ERA5 t): the usual first step.
  - **B** (GC t−6, ERA5 t): GC from ERA5 (t−18, t−12).
  - **C** (ERA5 t−6, GC t): GC from ERA5 (t−12, t−6).
  - **D** (GC t−6, GC t): step 3 of a rollout from (t−18, t−12).
- Offset = global TCWV change over the step (prediction − later input) minus ERA5's analysis
  change over the same step.

| Pair (earlier, later) | Offset, all (± s.e.) | 00Z | 06Z | 12Z | 18Z | Apparent tendency of the input pair |
|---|---|---|---|---|---|---|
| A (ERA5, ERA5) | **−0.290 ± 0.008** | −0.22 | −0.34 | −0.23 | −0.37 | −0.00 |
| B (GC, ERA5) | **−0.281 ± 0.007** | −0.23 | −0.31 | −0.23 | −0.35 | **+0.29** |
| C (ERA5, GC) | **−0.094 ± 0.011** | +0.00 | −0.17 | +0.01 | −0.22 | −0.29 |
| D (GC, GC) | **+0.001 ± 0.008** | +0.05 | −0.02 | +0.06 | −0.08 | −0.10 |

The later input in C is 0.29% drier than ERA5(t); in D it's 0.38% drier.

**Reading**
- **The earlier input doesn't matter.** B ≈ A, even though B's input pair carries an apparent
  +0.29% moistening tendency. The offset isn't GraphCast extrapolating the pair or reacting to
  ERA5's within-window drift between t−6 and t.
- **The current state (time t) decides it.** If it's an ERA5 analysis, GraphCast removes ~0.29%
  of global water in the step, beyond what ERA5's analysis does. If it's GraphCast's own state
  (already ~0.3% drier), the offset vanishes on 00Z/12Z steps (C) and almost everywhere (D).
- **So GraphCast_small has its own water equilibrium about 0.3–0.4% drier than ERA5 analyses
  and pulls any ERA5 state onto it in a single step.** It's a property of the state, not of
  the trajectory. With finding #12 (the same in 2010 and 2020), this isn't an out-of-sample
  effect: the model's learned humidity equilibrium is drier than the analyses it was trained to
  reproduce.
- From a fully model-own state (D), the step change tracks ERA5's analysis change including the
  12 h cycle: +0.15 / −0.17 / +0.17 / −0.15 vs ERA5 +0.11 / −0.16 / +0.11 / −0.07. That's the
  learned window cycle (#16) with no offset.
- On window-crossing steps, a state that's only one model step away from ERA5 (C) still loses
  an extra ~0.2%. So the relaxation is completed partly at the next window-crossing step. That
  fits the rollouts reaching their plateau over the first two steps.
- **Open:**
  - Why the equilibrium is drier. Candidates: a systematic bias of an MSE-trained model on
    skewed, non-negative humidity; the bf16 cast; or normalisation statistics.
  - Where in the network the state-dependent drying is applied. Compare layer activations for
    ERA5 vs GC states at the same time t, i.e. A vs C, and find the direction that separates
    them.
  - Whether the same holds for the full 0.25° model.

Outputs: `results/water_input_swap_2020-01.jsonl`, `figures/water_input_swap_2020-01.png`.

## Where the drying is carried: processor directions vs the grid-node skip path

```bash
source .venv/bin/activate
python scripts/drying_direction.py 2020-01     # learn on Jan 1-20 (79 steps), patch 44 held-out steps (Jan 21-31)
python scripts/grid_skip_test.py 2020-01       # swap the decoder's inputs, same 44 steps
python scripts/plot_drying_patch.py 2020-01    # -> figures/drying_patch_2020-01.png
```

**Setup:** two one-step runs per step t that differ only in the current input.
- **A** (ERA5 t−6, ERA5 t): offset −0.298 ± 0.014 on held-out steps.
- **C** (ERA5 t−6, GC t): offset −0.093 ± 0.019.
- The "gap" is A → C, and each patch is scored by the % of that gap it removes.

**1. Processor directions (`drying_direction.py`).** Pass 1 averaged δ = act_A − act_C after
processor steps 4, 8, 12, 16.
- *Global direction:* the mean over nodes and steps, [512].
- *Per-node shift:* the mean over steps at each node, [10242, 512].
- The global direction is stable: per-step cosine with the mean is 0.95–0.97 at every layer. But
  it explains only 1–3% of ‖δ‖², and δ itself is 16–21% of the activation norm.
- Pass 2 patched A at one layer each way:

| Layer | Full replacement with C's layer | Per-node shift | Global direction | Random direction (same norm) |
|---|---|---|---|---|
| 4 | −32% | −74% | −57% | +14% |
| 8 | −19% | −42% | −17% | +11% |
| 12 | −13% | −42% | −27% | −13% |
| 16 | −20% | −26% | −16% | **−94%** |

**No processor patch removes the drying, not even replacing the whole layer.** Every shift makes
it slightly worse. Full replacements also cost z500 skill (RMSE 2.46 → 2.8–3.1 gpm); the shifts
don't (2.46–2.48).

**2. Decoder inputs (`grid_skip_test.py`).** GraphCast's decoder (mesh2grid) takes the processor's
mesh-node output *and* the encoder's grid-node latents, which bypass the processor. Both were
swapped from C into A:

| Swapped into A | Offset | % of gap removed |
|---|---|---|
| nothing | −0.298 | 0 |
| processor output from C | −0.339 | −20 ± 4 |
| **grid-node latents from C** | **−0.043** | **124 ± 5** |
| both from C (sanity: decoder sees exactly C's inputs) | −0.093 | 100.1 ± 3.6 |

The result holds at every init hour (grid-only: 00Z +0.08, 06Z −0.15, 12Z +0.04, 18Z −0.14,
vs C 0.00 / −0.18 / +0.01 / −0.21). The grid latents differ between A and C by 17% of their
norm.

**Reading**
- **The first-step drying is carried by the encoder → decoder skip path at the grid nodes, not
  by the processor.** The ERA5 state at time t is encoded into grid-node latents that go straight
  to the decoder, and they alone set the extra ~0.3% water loss. That's why no processor probe,
  SAE feature (#10) or processor patch could find or remove it.
- The processor still matters for water: perturbing it in almost any direction, including a
  random one at layer 16, makes the drying *worse*. So the decoder's water output is sensitive to
  off-distribution processor states. This is secondary to the skip-path result.
- **Next:**
  - The grid-node latent is (I believe; to verify in the code) a per-grid-point function of
    that column's inputs, because grid nodes have no incoming edges in grid2mesh. So the drying
    should be traceable to specific input variables. Swap single input variables (q, T, z, winds,
    at t only) between ERA5 and GC inside the grid-node features.
  - Also map where the grid-skip contribution to the drying sits.

Outputs: `results/drying_direction_2020-01{.json,.npz}`, `results/grid_skip_test_2020-01.json`,
`figures/drying_patch_2020-01.png`.

## Which input variable drives the drying through the skip path

```bash
source .venv/bin/activate && python scripts/var_swap_test.py 2020-01     # -> results/var_swap_test_2020-01.json
```

**Per-column check.**
- *Code:* grid2mesh is one message-passing step, edges run only grid → mesh, and
  `include_sent_messages_in_node_update=False`. So grid nodes receive no messages, and each grid
  node's latent is an MLP of its own column's features plus fixed position features.
- *Empirical:* nudging q at t by +10% in one column (0°N, 180°E) changed **exactly one** grid-node
  latent, index 32580 = the expected one. All 10,242 mesh latents changed, as expected, since the
  mesh nodes do aggregate the grid.

**Test (44 held-out steps, Jan 21–31).** Take A's inputs (ERA5 t−6, ERA5 t), replace one variable
group *at time t only* with C's (GraphCast's own 6 h forecast of t), compute the grid-node latents
of those inputs, and run A with only its grid-node latents swapped. The processor and everything
else stay A's.

| Swapped at t (skip path only) | Offset | % of the A → C gap removed |
|---|---|---|
| none (A) | −0.298 | 0 |
| **specific humidity q** | **−0.046** | **+123 ± 6** |
| geopotential z | −0.251 | +23 ± 2 |
| temperature T | −0.277 | +10 ± 1 |
| MSL pressure | −0.292 | +3 |
| 2 m temperature | −0.300 | −1 |
| 6 h precipitation | −0.317 | −9 |
| u, v (13 levels) | −0.325 | −13 |
| 10 m u, v | −0.327 | −14 |
| vertical velocity w | −0.331 | −16 |
| all of the above | −0.044 | +124 ± 5 |

The single-group effects sum to 106%, so they're roughly additive. q dominates at every init
hour: 153 / 89 / 151 / 98% for 00 / 06 / 12 / 18Z.

**Reading**
- **The first-step drying is GraphCast_small's encoder reading ERA5's specific humidity at the
  current time, column by column, and passing it via the grid-node skip path to the decoder,
  which then removes ~0.3% of global water.** With GraphCast's own (drier) q in that path, the
  extra drying disappears. Other variables contribute little, and the dynamical fields (winds, w)
  slightly oppose it.
- This is a precise, local mechanism: a per-column map from input q to output q-increment through
  one MLP (encoder grid-node update) and the decoder's grid-node MLP. It's small enough to study
  directly, e.g. the response of that map to q at each level, and where it's nonlinear.
- **Next:**
  - Which levels of q matter (from #9, expect 700–925 hPa)?
  - Is the map's response to ERA5 vs GC q a shift or a gain? Plot the q-increment vs input q per
    level.
  - Does the full 0.25° model have the same skip-path mechanism?

Outputs: `results/var_swap_test_2020-01.json`.

## Humidity level by level in the skip path, and the per-column response

```bash
source .venv/bin/activate
python scripts/qlevel_swap.py 2020-01     # 44 held-out steps x (13 levels + all), ~12 min
python scripts/plot_qlevel.py 2020-01     # -> figures/qlevel_swap_2020-01.png
```

**Method:** the same held-out steps and skip-path-only swap as `var_swap_test.py`.
- q at time t is swapped from C (GraphCast's state) into A (ERA5's) at one level at a time.
- Each swap's output change is split by output level with the column weights W_k, giving an
  input-level → output-level matrix.
- **Response map:** with all-level q swapped, per column and level,
  d_in = q_ERA5(t) − q_GC(t) and d_out = predicted q(t+6) with ERA5 q in the skip path minus with
  GC q. Fit with cos-lat-weighted regression over all 65,160 columns × 44 steps.

**Drying removed by swapping one level** (% of the A → C gap):

| Level (hPa) | % removed |
|---|---|
| 1000 | 11 |
| **925** | **29** |
| **850** | **48** |
| 700 | 13 |
| 600 | 4 |
| 500 | 11 |
| 400 | 9 |
| 300 | 2 |
| ≤ 250 | ~0 |

The single levels sum to 125% (all levels together: 123%), so they're additive.

**Level → level:** each swap changes water almost only at the same output level. The diagonal
carries ≈ 100% of each row for 300–1000 hPa, so the map is local in height as well as in space.

**Per-column response** (d_out on d_in):

| Level (hPa) | Slope | Intercept (g/kg) | R² |
|---|---|---|---|
| 1000 | −0.82 | +0.0002 | 0.95 |
| 925 | −0.91 | +0.0015 | 0.98 |
| 850 | −0.93 | +0.0012 | 0.99 |
| 700 | −0.93 | 0.0000 | 0.99 |
| 500 | −0.93 | −0.0001 | 0.99 |
| 300 | −0.96 | 0.0000 | 1.00 |
| 100–250 | −0.92 to −0.97 | 0.0000 | 0.99–1.00 |

At 850 hPa the mean d_in is +0.023 g/kg, i.e. ERA5 is moister than GC, and the mean d_out is
−0.020 g/kg.

**Reading**
- **The skip path isn't a drying mechanism as such. It cancels ~93% of the current humidity
  input, column by column and level by level, almost perfectly linearly** (R² ≈ 0.99, zero
  intercept). Whatever q the grid column holds at time t, the skip path subtracts about 0.93 of
  it from the 6 h output. GraphCast_small therefore largely *re-synthesises* q(t+6) through its
  other paths, rather than adding a tendency to the input q.
- **The drying follows from that.** ERA5's lower-tropospheric q is on average slightly moister
  than GraphCast's own (+0.023 g/kg at 850 hPa). The skip path cancels 93% of whatever is in the
  input, so ERA5's extra moisture is largely discarded, and the forecast reverts to the model's
  own humidity in one step. This is the "drier equilibrium" of #17, seen mechanistically. 850 and
  925 hPa dominate because that's where ERA5's excess is largest.
- **Likely a general feature of how this residual model was trained, not a water-specific
  circuit.** GraphCast predicts the 6 h change and adds it to the input. A skip path that
  outputs ≈ −q_in lets the network predict q(t+6) almost from scratch.
- **Open:**
  - Do other variables show the same cancellation, e.g. T, z, winds? If so, it's an
    architectural habit.
  - How strongly does the full forecast (both paths) depend on input q at t? Persistence would
    require the processor path to restore most of it.
  - Does the re-synthesis via the coarser mesh (~2° vs the 1° grid) explain the grainy, slightly
    dry humidity of the model's own states?

Outputs: `results/qlevel_swap_2020-01{.json,_hist.npz}`, `figures/qlevel_swap_2020-01.png`.

## Per-column response for q, T, z and winds, split by path (skip, processor, full)

`python scripts/skip_response.py 2020-01`, then `python scripts/plot_skip_response.py 2020-01`.
Same 44 held-out steps (t from 21 Jan): A = (ERA5 t−6, ERA5 t), C = (ERA5 t−6, GC t). For each of
q, T, z, u, v, the swap S puts C's value at time t (all levels) into A's inputs, then:
- **full**: S run end to end;
- **skip**: A with only the grid-node latents from S;
- **processor**: A with only the processor output (mesh latents into the decoder) from S.

d_in = ERA5 − GC at t; d_out = predicted V(t+6) under A minus under the swap; cos-lat weighted
per-level regression over all columns. InputsAndResiduals adds V(t) to the decoded change, so
**full slope = 1 + skip + processor + interaction** and is the share of the input anomaly the
forecast keeps. The interaction term is |≤ 0.003| everywhere: the two paths add linearly.

Slopes (R² of the per-column fit in brackets):

| Var | Level | Full (kept) | Skip | Processor |
|---|---|---|---|---|
| q | 850 | +0.31 (0.24) | −0.93 (0.99) | +0.24 (0.16) |
| q | 500 | +0.30 (0.23) | −0.93 (0.99) | +0.24 (0.16) |
| q | 250 | +0.13 (0.08) | −0.97 (1.00) | +0.10 (0.05) |
| T | 850 | +0.26 (0.34) | −0.88 (0.97) | +0.13 (0.14) |
| T | 500 | +0.19 (0.25) | −0.91 (0.98) | +0.10 (0.10) |
| T | 1000 | +0.41 (0.67) | −0.70 (0.94) | +0.10 (0.17) |
| z | 850 | +0.27 (0.35) | −0.48 (0.85) | −0.25 (0.33) |
| z | 500 | +0.41 (0.51) | −0.28 (0.60) | −0.32 (0.40) |
| z | 250 | +0.50 (0.60) | −0.17 (0.28) | −0.34 (0.39) |
| u | 850 / 500 / 250 | +0.16 / +0.15 / +0.13 | −0.91 / −0.95 / −0.95 (0.99) | +0.07 / +0.10 / +0.07 |
| v | 850 / 500 / 250 | +0.15 / +0.13 / +0.10 | −0.92 / −0.96 / −0.96 (0.99) | +0.06 / +0.09 / +0.06 |

Full table for all 13 levels in `results/skip_response_2020-01.json`. Skip slopes for q, T, u, v
are −0.87 to −0.97 at 100–850 hPa, weaker at 925–1000 hPa (−0.70 to −0.91) and for q at 50 hPa
(−0.53).

**q, global water.** Of the global-water anomaly d_in (ERA5 minus GC water at t), the full
forecast keeps **28%** (mean of 44 steps): identity 1, skip −0.88, processor +0.13, interaction
≈ +0.03.

**Reading**
- **The skip-path cancellation is general, not water-specific.** For q, T, u and v, the skip
  path cancels 87–97% of the column's input at t through most of the troposphere, with
  R² ≈ 0.97–1.00. Geopotential is the exception: the skip path cancels only 15–48%, and the
  processor cancels a further 25–35% non-locally.
- **The full forecast keeps only 10–40% of a t-input difference between ERA5 and GC's state.**
  q 25–33% in the troposphere, T 16–41%, winds 10–25%, z 27–61%. The processor restores
  little: +0.1 to +0.26 for q and T, under +0.15 for winds.
- **Caveat on what "kept" means.** Both runs share the ERA5 t−6 input, and GC's state at t is
  GraphCast's own forecast from it. So d_in is the 6 h forecast error at t: mostly small-scale,
  and inconsistent with the t−6 state. A model that leaned on the (t−6, t) pair would be expected
  to discount it. The 28% therefore measures how far the forecast trusts a t-value that departs
  from its own trajectory. It does not measure persistence of ordinary weather anomalies. The
  per-column fit is excellent for the skip path but poor for the full forecast (R² 0.06–0.35 for
  q, T and winds), so much of the response is non-local.
- **Why z differs, as a hypothesis:** GC's z errors are smooth and large-scale (and z is a
  vertical integral of T), so a per-column filter discards less of them. This would fit a
  decoder that keeps large scales and discards small-scale departures. Not tested.
- **For the drying:** ERA5's extra lower-tropospheric moisture is a t-input departure of this
  kind, so the forecast keeps about 28% of it and the rest is lost in step 1. That is the
  −0.3% offset of #17.
- **Open:**
  - Swap the t−6 input as well (or instead). Does the forecast's q(t+6) follow the t−6 state, i.e.
    does GraphCast extrapolate the trajectory rather than re-synthesise from scratch?
  - Scale dependence: apply smooth large-scale vs small-scale q perturbations to ERA5 inputs and
    compare the share kept.

Outputs: `results/skip_response_2020-01.json`, `figures/skip_response_2020-01.png`.

## Does the forecast follow its trajectory? Shifting t−6, t, or both

`python scripts/tm6_response.py 2020-01`, then `python scripts/plot_tm6_response.py 2020-01`.
Same 44 held-out steps. d = ERA5(t) − GC(t) per variable. Starting from A = (ERA5 t−6, ERA5 t),
subtract d at t only (= the swap in `skip_response.py`), at t−6 only, or at both (the whole
input trajectory shifted, consistent in time). Share kept = slope of d_out on d, per level. For
the t−6 shift the response is also split by path. Groups: q, T, z, u, v one at a time, and all
five together. q is clipped at 0 after shifting.

Share of the departure kept at t+6 (one variable shifted):

| Var | Level | t only | t−6 only | both | t + t−6 |
|---|---|---|---|---|---|
| q | 850 | +0.31 | −0.01 | +0.29 | +0.30 |
| q | 500 | +0.30 | −0.01 | +0.29 | +0.29 |
| T | 850 | +0.26 | −0.00 | +0.25 | +0.25 |
| T | 1000 | +0.41 | −0.04 | +0.37 | +0.37 |
| z | 500 | +0.41 | +0.05 | +0.45 | +0.45 |
| z | 850 | +0.27 | +0.06 | +0.33 | +0.33 |
| u | 500 / 850 | +0.15 / +0.16 | −0.00 / +0.00 | +0.15 / +0.16 | same |
| v | 500 / 850 | +0.13 / +0.15 | −0.00 / +0.00 | +0.12 / +0.15 | same |

- The t−6 response is |≤ 0.01| for q, T, u and v through 150–925 hPa. It reaches up to +0.07 only
  at 50 hPa and for z, which gets +0.04 to +0.07 at every level, mostly through the skip path.
  The t−6 skip and processor contributions are each ≲ 0.01 for q.
- Shifting all five variables together gives the same picture: q kept 0.24–0.34 in the
  troposphere, T 0.17–0.38, z 0.40–0.57, u/v 0.13–0.26; t−6 ≈ 0.
- The responses add: both = t + t−6 to within 0.01 everywhere.
- **Global water anomaly kept:**
  - q shifted: t 0.28, t−6 0.01, both 0.27.
  - All five shifted: t 0.32, t−6 0.01, both 0.33.

**Reading**
- **No: the forecast doesn't follow its trajectory.** GraphCast_small hardly uses the t−6 input
  for these departures. Shifting the whole input trajectory, so the inputs are consistent in
  time, keeps no more than shifting t alone. So the low "kept" share of #21 is **not** the model
  trusting t−6 over an inconsistent t. It's a property of the map from the current state to the
  forecast: a departure d from GC's own state is damped by 65–90% in one step, whenever it
  appears.
- **The global-mean part is damped too.** About 70% of ERA5's extra global water is lost even when
  q, T, z and winds are all shifted consistently at both times. So this isn't just smoothing of
  small-scale detail, which would leave the mean alone.
- **Open:**
  - Does the model read humidity off inputs we haven't shifted (vertical velocity, surface
    fields, 6 h precipitation, the forcings)? Shift every state input to GC's at both times;
    this is close to the (GC, GC) case of #17, where the offset was 0.
  - Scale dependence: add smooth large-scale vs small-scale q perturbations, including a
    uniform offset, to ERA5 inputs and measure the share kept.

Outputs: `results/tm6_response_2020-01.json`, `figures/tm6_response_2020-01.png`.

## Shifting every state input, at both times

`python scripts/allstate_response.py 2020-01`, then `python scripts/plot_allstate_response.py 2020-01`.
Same design as `tm6_response.py`: d = ERA5(t) − GC(t), subtracted at t, at t−6 or at both. The
groups grow:
- q alone;
- q, T, z, u, v;
- **every state input**, i.e. every input GraphCast also predicts: the five plus vertical
  velocity, MSL pressure, 2 m temperature, 10 m winds and 6 h precipitation;
- **every state input except q**.

Only the forcings (TOA radiation, time of day/year) and static fields stay as in A. q and 6 h
precipitation are clipped at 0.

Share kept with both times shifted:

| Response of | Level | q only | Five | Every state input | Every input except q |
|---|---|---|---|---|---|
| q | 850 | 0.29 | 0.28 | 0.29 | −0.01 |
| q | 500 | 0.29 | 0.30 | 0.30 | +0.01 |
| q | 1000 | 0.33 | 0.34 | 0.36 | +0.03 |
| T | 850 | | 0.27 | 0.26 | 0.25 |
| z | 500 | | 0.45 | 0.46 | 0.46 |
| u / v | 500 | | 0.17 / 0.13 | 0.16 / 0.12 | 0.15 / 0.12 |

Shifting t−6 alone stays ≈ 0 in every group (|≤ 0.01| for q).

Global water anomaly kept (mean ± se over 44 steps):

| Group | t only | t−6 only | Both |
|---|---|---|---|
| q only | 0.28 ± 0.02 | 0.01 | 0.28 ± 0.02 |
| Five | 0.32 ± 0.03 | 0.01 | 0.33 ± 0.02 |
| Every state input | 0.29 ± 0.02 | −0.00 | **0.28 ± 0.02** |
| Every input except q | −0.09 ± 0.02 | −0.01 | −0.07 ± 0.02 |

**Reading**
- **No: even with every state input moved to GC's at both times, the forecast keeps only ~28% of
  the departure in q.** The same holds for T (0.18–0.39), u/v (0.12–0.27) and z (0.35–0.49).
- **The model doesn't read humidity off the other inputs.** Moving everything except q changes
  predicted q by ≈ 0 per column. Globally it nudges water slightly the *other* way (−0.07). So the
  "expectation" that pulls q back isn't inferred from vertical motion, surface fields or recent
  rainfall.
- What's left unchanged is the forcings and static fields. So for these departures, the one-step
  map itself is strongly contracting: the forecast moves only ~0.15–0.45 per unit of input
  departure. The departure is in exactly the direction separating ERA5 analyses from GraphCast's
  own forecasts.
- **This can't be true of every direction.** A model that kept 30% of every anomaly would forecast
  badly, so the damping must be specific to this kind of departure (forecast-error-like,
  analysis-increment-like). A hypothesis, not tested: under MSE training GraphCast learned that
  departures of this kind don't persist in ERA5. ERA5's own assimilation-window resets (#13)
  remove analysis moistening, which would make that partly correct for ERA5 itself.
- **Open:**
  - Compare the share kept for other perturbation shapes: a real weather anomaly (the
    difference between two dates' states), smooth large-scale vs small-scale q, and a uniform q
    offset.
  - Measure how much of d ERA5's own next analysis keeps (ERA5(t+6) under a perturbed history
    isn't available; proxy: regress ERA5's 6 h change on d).

Outputs: `results/allstate_response_2020-01.json`, `figures/allstate_response_2020-01.png`.

## Is the damping specific to the ERA5 − GC departure? Perturbation shapes

`python scripts/perturb_shapes.py 2020-01` (lag 5 days, eps 0.1), then
`python scripts/plot_perturb_shapes.py 2020-01`.
Same 44 held-out steps. Each perturbation is added to A's inputs at **both** times. Share kept =
projection slope Σw·x·y / Σw·x² per level (through the origin, so it also works for constant
offsets), with x = the perturbation at t and y = the change in predicted V(t+6). Ordinary
regression slopes agree to ±0.01 except for the uniform cases.

| Perturbation (q unless stated) | 850 hPa | 500 hPa | 250 hPa | Global water kept |
|---|---|---|---|---|
| ERA5 − GC departure d (reference) | 0.29 | 0.29 | 0.13 | 0.27 ± 0.02 |
| d, small-scale part (d − Gaussian σ = 5 grid pts, ~550 km) | 0.26 | 0.26 | 0.11 | n/a (net ≈ 0) |
| d, large-scale part | 0.74 | 0.76 | 0.55 | 0.735 ± 0.006 |
| Real 5-day weather change × 0.1 | 0.67 | 0.71 | 0.52 | n/a (net ≈ 0) |
| Same × 0.2 (linearity) | 0.67 | 0.72 | 0.52 | |
| Real weather change, every state input | 0.68 | 0.74 | 0.62 | |
| +1% q everywhere | 0.73 | 0.71 | 0.75 | 0.749 ± 0.005 |
| + constant per level (1% of level mean) | 0.81 | 0.86 | 0.90 | 0.791 ± 0.003 |

Real weather change with every state input perturbed, other variables kept: T 0.82–0.91,
z 0.93–0.97, u 0.80–0.91, v 0.76–0.90.

- The small-scale part holds most of d's variance: rms at 850 hPa is 0.47 g/kg, against 0.08 g/kg
  for the large-scale part.
- Global-water ratios for the small-scale and weather perturbations are meaningless. Their net
  global water is ≈ 0, so the ratio's denominator is ≈ 0, and it came out at −25 ± 35 and +4.4.
- The response is linear: doubling the weather perturbation leaves the share unchanged.

**Reading**
- **The damping is mostly about scale, not about this departure.**
  - d is kept ~0.29 because it's dominated by small-scale (≲ 500 km) humidity structure. Its own
    large-scale part is kept ~0.75.
  - A real weather change in q is kept 0.6–0.7, and its T, z and winds 0.8–0.97.
  - So GraphCast_small mostly keeps large-scale and real weather signals, and discards
    small-scale humidity detail. That fits the known MSE smoothing, and the 2° processor mesh
    can't represent those scales anyway.
- **Large-scale moisture is still pulled back, by about 25% per step.** Uniform moistening (+1% or
  a constant per level) is kept 0.71–0.90 per level, and 0.75–0.79 of the global water. This is a
  genuine restoring tendency towards the model's own humidity climate, with an e-folding time of
  roughly a day. It acts on every scale.
- **What this does to #22's "not just smoothing" reading:**
  - The departure's global water is kept 0.27, but its large-scale part alone is kept 0.74.
  - If the responses add (#22 found they do, to within 0.01), the small-scale part's response
    carries a net drying of roughly 0.45 of the departure's water. Damping ERA5's small-scale
    moisture structure isn't water-neutral.
  - So the first-step drying is mostly the smoothing of ERA5's small-scale humidity, plus the
    ~25% pull-back of any large-scale excess.
  - This split is inferred from additivity, not measured directly.
- **Open:**
  - Measure the net-water response to the small-scale part directly, in absolute units, and
    see where it comes from (moist peaks damped more than dry troughs?).
  - The ~25% pull-back of large-scale moisture: is it toward a fixed climatology, or toward
    something set by the forcings (time of year/day)?

Outputs: `results/perturb_shapes_2020-01.json`, `figures/perturb_shapes_2020-01.png`.

## July 2020: does the water story hold in another season?

`python scripts/fetch_era5_month.py 2020-07` (126 times, ~60 min, ~30 GB streamed, ~2.5 GB kept).
Then, all with `2020-07`: `water_deficit`, `summ_deficit`, `era5_water_budget`, `grid_skip_test`,
`var_swap_test`, `qlevel_swap`, `perturb_shapes`. Then `python scripts/compare_months.py 2020-01 2020-07`
and `python scripts/plot_compare_months.py 2020-01 2020-07`. Pipeline: `july.sh` in the session
scratchpad; per-stage logs in `logs/july_*.log`.

| | Jan 2020 | Jul 2020 |
|---|---|---|
| Global water (10¹⁶ kg) | 1.24 | 1.38 |
| Step-1 deficit vs ERA5 analysis | −0.29% | −0.22% |
| Region carrying most of it (total error) | SH extratropics −0.13, tropics −0.08, NH extra −0.08 | NH extratropics −0.13, SH extra −0.07, tropics −0.02 |
| Ocean / land | −0.23 / −0.06 | −0.13 / −0.09 |
| Share at 850 + 925 hPa | 61% | 49% (more at 400–600 hPa) |
| ERA5 hourly budget residual at 10 / 22 UTC | −0.32 / −0.07% | **−0.74 / −0.42%** |
| ERA5 E − P per 6 h | −0.12% | +0.03% |
| GC step change 00/06/12/18Z | −0.11 / −0.50 / −0.12 / −0.44 | +0.08 / −0.55 / +0.02 / −0.40 |
| ERA5 analysis change 00/06/12/18Z | +0.10 / −0.11 / +0.10 / −0.11 | +0.37 / −0.36 / +0.32 / −0.28 |
| Deficit vs analysis by init hour | −0.24 to −0.42 | −0.17 to −0.26 |
| Deficit vs ERA5 E − P (mean; 00Z/12Z) | −0.175 (−0.03 / +0.05) | −0.24 (−0.01 / +0.02) |
| Offset A (ERA5, ERA5) / C (ERA5, GC) | −0.30 / −0.09 | −0.21 / −0.03 |
| Grid-latent (skip) swap: gap removed | 124% | 96% |
| Processor swap: gap removed | −20% | +10% |
| q only in skip path / T only | 123% / 10% | 99% / 8% |
| Drying share by q level 850 / 925 / 700 | 48 / 29 / 13% | 32 / 15 / 13% (400–600 hPa: 41% vs 24%) |
| Skip-path q response slope 850 / 500 hPa | −0.93 / −0.93 | −0.93 / −0.94 |
| q kept at 850 hPa: d / small / large / 5-day weather / +1% | 0.29 / 0.26 / 0.74 / 0.67 / 0.73 | 0.27 / 0.23 / 0.73 / 0.62 / 0.71 |
| Global water kept: d / large part / +1% / +constant | 0.27 / 0.735 / 0.749 / 0.791 | 0.28 (± 0.28) / 0.750 / 0.740 / 0.786 |
| Real weather change, every input: T / z / u kept at 500 hPa | 0.87 / 0.93 / 0.86 | 0.85 / 0.92 / 0.84 |

(The July d global-water ratio is noisy, ± 0.28, because one or more steps had a near-zero water
anomaly in the denominator; the per-level values are stable.)

**Reading**
- **The mechanism is the same in July.** The drying is still carried by the skip path (96%) and
  by current-time q (99%), with an unchanged per-column cancellation (−0.93). The perturbation
  responses are essentially unchanged: small scales ~0.25 kept, large-scale and uniform ~0.75,
  real weather 0.6–0.9.
- **Size and location change with the season.**
  - The deficit is smaller in July (−0.22% vs −0.29%).
  - It moves with the summer hemisphere: SH extratropics in January, NH extratropics in July.
  - In July it reaches higher, with more drying at 400–600 hPa, as expected for a deeper summer
    moist layer.
- **ERA5's assimilation-window cycle is about twice as large in July**: 10 UTC reset −0.74%,
  22 UTC −0.42%, and 6 h analysis changes of ±0.3–0.4%. GraphCast's step-1 cycle follows the
  same phase (06/18Z drying, 00/12Z flat or slightly moistening), with a swing of ~0.5% vs
  ERA5's ~0.66%. As in January, on steps without a window start (00Z/12Z) GraphCast matches ERA5's
  own E − P (−0.01, +0.02). The offset vs the analysis is −0.17 to −0.26 at every init hour.
  So #16's picture (learned window cycle + uniform offset) holds, and the learned cycle is
  seasonal.
- **#14's "~40% of the deficit is ERA5's artefact" is January-specific.** In July, scoring against
  ERA5's E − P doesn't shrink the deficit (−0.24% vs −0.22%), because July's resets are larger
  and the window-crossing steps dominate.

Outputs: `results/*_2020-07*`, `results/compare_months_2020-01_2020-07.json`,
`figures/compare_months_2020-01_2020-07.png`.


## July 2020: does jet feature 277 hold in another season? (2026-10-28)

Commands (scripts made month-aware: `feature_fields.py <sae> [month]`; `intervene.py` writes
`_<month>`-suffixed outputs for a month other than the SAE's, keeps the January controls and
adds SH-footprint columns):

    python scripts/dump_month.py 2020-07 12                                  # 124 inits, ~0.35 s each, 1.3 GB
    python scripts/feature_fields.py sae/2020-01_layer0012_k32_lat4096 2020-07   # .venv-sae
    python scripts/intervene.py sae/2020-01_layer0012_k32_lat4096 277 2020-07   # 319 s
    python scripts/intervene.py sae/2020-01_layer0012_k32_lat4096 277 2020-01   # rerun for SH columns; NH numbers unchanged
    python scripts/feature_season.py sae/2020-01_layer0012_k32_lat4096 277     # .venv-sae

| feature 277 | Jan 2020 | Jul 2020 |
|---|---|---|
| density | 7.6% | 1.7% |
| activation share NH / tropics / SH | 99.3 / 0.5 / 0.2% | 33.6 / 0.0 / 66.4% |
| zonal-mean activation peak | ~28°N | ~27°S (secondary 35–50°N) |
| anomaly corr with \|V250\| global (rank of 4096) | 0.32 (1) | 0.21 (6) |
| NH anomaly corr \|V250\| (rank) | 0.45 (1) | 0.21 (6) |
| SH anomaly corr \|V250\| (rank) | 0.07 (97) | 0.21 (10) |
| mean \|V250\| where active NH / SH (m/s) | 52 / 70 | 35 / 56 |
| share of NH / SH jet nodes (\|V250\| >= 40) covered | 56% / 0.4% | 14% / 9% |
| best SH jet features | 3153, 1252, 3262 | 3153, 3262, 1252 |
| ablation (x0) on NH / SH jet in footprint, m/s | -6.05 / -0.48 | -2.65 / -2.69 |
| x0.5 / x2 / x4, NH in footprint | -3.03 / +6.12 / +18.0 | -1.33 / +2.66 / +8.0 |
| x4, SH in footprint | +1.43 | +8.23 |
| 10 controls, max \|mean\| (x0 / x4) | 0.004 / 0.016 | 0.008 / 0.017 |
| rms dz500 at x0 (gpm) | 2.35 | 0.55 |

Reading:
- 277 is the **winter-hemisphere subtropical jet**: its activation peak sits on the subtropical
  jet's equatorward flank in both months (28°N in January, 27°S in July), not on the NH jet as such.
- With the January dictionary it is weaker and less specific in July (fires 4x less, ~5x smaller
  mean activation, tracking corr 0.21). July is off-distribution for this SAE, so part of the drop
  may be the dictionary, not the model.
- The causal effect transfers: ablation slows the jet in its footprint in both hemispheres, linear
  in the scale, controls ~0. Smaller in m/s because the activation being removed is smaller.
- The SH polar-front jet (50-60°S) is carried by other features (3153, 3262, 1252) in both months.

Outputs: `activations/2020-07/layer0012_*`, `sae/.../fields_2020-07/`,
`results/intervene_277_2020-07*.{jsonl,npz}`, `results/feature_season_277_2020-01_2020-07.json`,
`figures/feature_season_277_2020-01_2020-07.png`.


## Layer-12 SAE on January + July 2020: jet features by hemisphere (2026-10-28)

`train_sae.py` now takes months joined by `+` (config gets `"months"`; `"month"` stays the first,
which is what export/feature_fields default to); last 4 days of each month held out.
`intervene.py` / `feature_season.py` add `_2020-01+2020-07` to outputs from a multi-month SAE.
`intervene.py` widens the control window (density 1/3-3x, then |corr| < 0.05) only if fewer than
10 controls qualify (needed for 2788). New: `jet_features.py <sae> [old_sae old_feature]`.

    python scripts/train_sae.py 12 2020-01+2020-07 200e6       # 216 train / 32 val files, 683 s
    python scripts/export_sae.py  sae/2020-01+2020-07_layer0012_k32_lat4096
    python scripts/feature_fields.py sae/2020-01+2020-07_layer0012_k32_lat4096 2020-01   # and 2020-07
    python scripts/jet_features.py sae/2020-01+2020-07_layer0012_k32_lat4096 sae/2020-01_layer0012_k32_lat4096 277
    python scripts/intervene.py sae/2020-01+2020-07_layer0012_k32_lat4096 <f> <month>   # f = 2795, 2788, 325
    python scripts/feature_season.py sae/2020-01+2020-07_layer0012_k32_lat4096 <f>

SAE: val FVU 0.117 (Jan-only SAE 0.124), 0 dead, all 4096 fire on validation.
Features beating the shuffled-time null on |V250| anomaly corr: 852 (Jan), 557 (Jul).

Top jet features (|V250| anomaly corr within the hemisphere, Jan / Jul):

| feature | role | NH corr | SH corr | density | mean lat |
|---|---|---|---|---|---|
| 2795 | SH jet, all year | 0.06 / 0.00 | 0.62 / 0.66 | 10.6 / 16.4% | -43 / -36 |
| 3254 | SH jet (secondary) | 0.01 / 0.00 | 0.28 / 0.27 | 3.7 / 5.1% | -42 / -36 |
| 2788 | NH jet, all year | 0.42 / 0.41 | 0.01 / 0.07 | 16.8 / 8.9% | 42 / 51 |
| 3189, 262 | NH jet, poleward side | 0.24-0.29 | ~0.03 | 5-14% | 46-57 |
| 325 | NH winter subtropical jet | 0.58 / 0.22 | 0.02 / 0.08 | 10.8 / 0.6% | 36 / 35 |
| 1436 | flips hemisphere with season (78% NH Jan, 80% SH Jul) | 0.10 / 0.06 | 0.06 / 0.08 | 1.7 / 0.9% | 26 / -27 |

Closest to old 277 (decoder cosine): 325 (0.72), 3764 (0.70, Jan NH subtropical, 25°N), 2795 (0.58).
No feature has corr > 0.1 on both the January NH and the July SH jet.

Splice-and-ablate, mean delta|V250| after one step (m/s), Jan / Jul:

| | 2795 (SH) | 2788 (NH) | 325 (NH winter subtropical) |
|---|---|---|---|
| jet points covered | SH 83 / 86% | NH 72 / 67% | NH 71 / 19% |
| x0, own jet in footprint | -10.66 / -11.75 | -5.74 / -5.18 | -7.19 / -2.52 |
| x0, whole own-hemisphere jet | -9.14 / -10.37 | -4.22 / -3.65 | -5.13 / -0.63 |
| x0.5 / x2 / x4 (footprint, Jan) | -5.36 / +10.67 / +29.79 | -2.95 / +6.25 / +18.79 | -3.63 / +7.48 / +20.59 |
| x0, other-hemisphere jet | -0.06 / 0.00 | 0.00 / -0.02 | 0.00 / -0.02 |
| elsewhere | -0.05 / -0.06 | -0.02 / -0.02 | -0.02 / -0.003 |
| controls max abs (x0) | 0.034 / 0.045 | 0.009 / 0.074 | 0.015 / 0.044 |
| rms dz500 at x0 (gpm) | 3.1 / 4.5 | 1.6 / 0.8 | 1.2 / 0.2 |

Reading:
- The one-month dictionary's "277 moves to the SH in July" (#26) was mostly the dictionary: with
  July in training, the SH jet gets its own feature (2795) in both seasons, and 277's role splits
  into 325 (NH winter subtropical) and 3764.
- Each hemisphere has a year-round jet feature that follows the jet's seasonal migration
  (equatorward in winter) and drives it causally in both seasons; the NH winter subtropical jet
  gets a dedicated, season-specific feature.
- 2795's edit is the largest and most complete of any feature tested (85% of the SH jet; -10 m/s
  over the whole SH jet).

Outputs: `sae/2020-01+2020-07_layer0012_k32_lat4096/` (incl. `jet_features.json`, `fields_2020-0{1,7}/`),
`results/intervene_{2795,2788,325}*2020-01+2020-07*`, `results/feature_season_*_2020-01+2020-07.json`,
`figures/feature_season_{2795,2788,325}_2020-01_2020-07_2020-01+2020-07.png`.


## Rollouts for jet features 2795 and 2788, January and July (2026-10-28)

`rollout_balance.py` takes `[n_steps] [month]`, uses the month's ERA5 mean for the natural-anomaly
reference, and adds balance for 20-70S (`balance_sh`, `ref_*_sh`) next to 20-70N. Outputs get the
same suffixes as `intervene.py`. New: `summ_rollouts.py`, `plot_rollouts_compare.py`.
Control feature 1535 (the first of the shared 10 controls; the strict control window gives the same
15 candidates for 2795, 2788 and 325, so the same seed draws the same 10).

    python scripts/rollout_balance.py sae/2020-01+2020-07_layer0012_k32_lat4096 <f> 1535 20 <month>   # ~4-6 min each
    python scripts/summ_rollouts.py old277_Jan=results/rollout_277.jsonl:NH 2795_Jan=...:SH ...
    python scripts/plot_rollouts_compare.py

Mean delta |V250| on the own-hemisphere jet (m/s) at 6 / 12 / 24 / 48 / 72 / 120 h:

| run | pulse x0 | every-step x0 | pulse x4 | control x4 (120 h) |
|---|---|---|---|---|
| 277 Jan (NH) | -3.7 / -2.3 / -1.5 / -1.1 / -1.0 / -1.3 | ... / -10.8 | +10.9 / +7.7 / +3.4 / +1.3 / +0.1 / -1.6 | -0.05 |
| 2795 Jan (SH) | -9.1 / -3.2 / -3.6 / -2.4 / -2.3 / -2.9 | ... / -24.0 | +25.6 / +9.9 / +5.8 / +1.1 / -0.5 / -4.2 | -0.10 |
| 2795 Jul (SH) | -10.4 / -4.7 / -4.2 / -2.9 / -2.7 / -3.3 | ... / -26.5 | +28.8 / +14.8 / +5.8 / +1.9 / -0.4 / -3.9 | -0.05 |
| 2788 Jan (NH) | -4.2 / -2.6 / -2.4 / -1.9 / -1.8 / -2.3 | ... / -16.9 | +13.7 / +6.8 / +4.4 / +1.0 / -0.6 / -4.1 | -0.01 |
| 2788 Jul (NH) | -3.4 / -2.6 / -2.3 / -2.1 / -2.6 / -4.8 | ... / -21.7 | +11.3 / +5.5 / +1.2 / -3.6 / -6.7 / -11.2 | -0.05 |

Sign split: with dV(a) = L a + E for a change a in the feature's scale (x0: a = -1; x4: a = +3),
L = (dV_x4 - dV_x0)/4 follows the edit, E = (3 dV_x0 + dV_x4)/4 doesn't.

| run | L left (fraction of 6 h) at 12/24/48/72/120 h | E (m/s) at 24/48/72/120 h | balance corr 6/12/24/120 h (natural) |
|---|---|---|---|
| 277 Jan | 0.68 / 0.34 / 0.16 / 0.07 / -0.02 | -0.3 / -0.5 / -0.8 / -1.4 | -0.07 / 0.61 / 0.72 / 0.85 (0.91) |
| 2795 Jan | 0.38 / 0.27 / 0.10 / 0.05 / -0.04 | -1.2 / -1.5 / -1.9 / -3.2 | 0.14 / 0.68 / 0.82 / 0.90 (0.94) |
| 2795 Jul | 0.50 / 0.25 / 0.12 / 0.06 / -0.02 | -1.7 / -1.7 / -2.1 / -3.5 | 0.12 / 0.67 / 0.76 / 0.88 (0.92) |
| 2788 Jan | 0.52 / 0.38 / 0.17 / 0.07 / -0.10 | -0.7 / -1.2 / -1.5 / -2.7 | 0.24 / 0.69 / 0.77 / 0.88 (0.91) |
| 2788 Jul | 0.55 / 0.23 / -0.10 / -0.28 / -0.43 | -1.4 / -2.4 / -3.7 / -6.4 | 0.25 / 0.78 / 0.85 / 0.92 (0.94) |

Reading:
- Same life cycle as 277 for every feature, month and hemisphere: unbalanced at 6 h, rebalanced
  by 12 h, near natural balance by 5 days.
- The edit's own (sign-following) effect decays with an e-folding time of ~1 day and is ~0 by 5 days.
- The leftover slowdown at 3-5 days is sign-independent, so #6's "lasting balanced remnant"
  (-1.3 m/s at 5 days for 277) is not a memory of the edit's direction. A likely cause is the
  metric: any jet-scale perturbation displaces the jet, and the mean speed on the unperturbed
  jet's points then drops. Untested. Controls (x4) show none of it, so it needs a jet-scale edit.
- July NH (2788): the weaker summer jet is the noisiest; L changes sign after 2 days.

Outputs: `results/rollout_{2795,2788}*_2020-01+2020-07.jsonl` and `_maps.npz`, `results/summ_rollouts.json`,
`figures/rollouts_compare_jet_features.png`.


## Is the leftover rollout slowdown jet displacement? (2026-10-28)

`rollout_balance.py` now also records, per hemisphere and condition (against base at the same
lead): speed on the run's own jet points (`dws_ownjet_*`, >= 40 m/s, |lat| >= 15), band-mean
speed and speed^2 over 20-70 (`dmean_ws_*`, `dke_*`), zonal-mean jet maximum over 15-80 and its
latitude (`dzmax_*`, `dzlat_*`). `summ_rollouts.py` splits each into L (follows the edit, per unit)
and E (sign-independent). Reran the 277 rollout (old SAE, control 74; old numbers reproduced)
and the four 2795 / 2788 rollouts (control 1535); ~25 min in all.

Sign-independent part E at 24 / 48 / 72 / 120 h:

| run | unedited jet's points (m/s) | own jet points (m/s) | band-mean speed (m/s) | zonal-mean max (m/s) |
|---|---|---|---|---|
| 277 Jan NH | -0.30 / -0.51 / -0.75 / -1.42 | -0.21 / -0.14 / -0.08 / -0.05 | +0.03 / 0.00 / -0.03 / +0.04 | -0.28 / -0.15 / -0.20 / +0.07 |
| 2795 Jan SH | -1.22 / -1.53 / -1.87 / -3.21 | -0.27 / -0.18 / -0.02 / -0.02 | +0.08 / +0.06 / +0.04 / -0.03 | -0.11 / -0.24 / +0.04 / -0.43 |
| 2795 Jul SH | -1.69 / -1.73 / -2.11 / -3.46 | -0.66 / -0.40 / -0.26 / +0.04 | -0.07 / -0.09 / -0.08 / -0.01 | -0.89 / -0.58 / -0.49 / +0.01 |
| 2788 Jan NH | -0.71 / -1.19 / -1.50 / -2.75 | +0.12 / -0.15 / -0.14 / +0.07 | +0.09 / -0.04 / -0.09 / +0.02 | +0.37 / +0.29 / +0.31 / +0.13 |
| 2788 Jul NH | -1.41 / -2.42 / -3.64 / -6.34 | +0.10 / 0.00 / -0.05 / -0.03 | +0.07 / -0.02 / +0.04 / +0.06 | +0.07 / -0.04 / -0.02 / -0.34 |

Sign-following part L, per unit of edit, at 6 h and at 120 h (fraction left):

| run | unedited jet's points | own jet points | band-mean speed | zonal-mean max |
|---|---|---|---|---|
| 277 Jan | 3.65 -> -0.08 (-2%) | 2.91 -> 0.31 (11%) | 1.43 -> 0.10 (7%) | 3.26 -> 0.40 (12%) |
| 2795 Jan | 8.67 -> -0.32 (-4%) | 4.80 -> 0.33 (7%) | 2.45 -> 0.25 (10%) | 5.73 -> 0.82 (14%) |
| 2795 Jul | 9.81 -> -0.15 (-2%) | 6.21 -> 0.41 (7%) | 4.45 -> 0.34 (8%) | 7.69 -> 1.38 (18%) |
| 2788 Jan | 4.48 -> -0.43 (-10%) | 2.66 -> 0.36 (14%) | 2.59 -> 0.24 (9%) | 2.89 -> 0.40 (14%) |
| 2788 Jul | 3.68 -> -1.59 (-43%) | 1.72 -> 0.16 (9%) | 0.93 -> 0.17 (18%) | 2.15 -> 0.39 (18%) |

Controls (x4 pulse) stay within ±0.1 m/s on every measure; zonal-max latitude changes are a few
tenths to ~2 degrees and change sign between leads (1-degree argmax, noisy).

Reading:
- Yes, it's displacement. On every measure that a sideways shift doesn't count as slowing, the
  sign-independent part is ~0 after day 1. On the unedited jet's points it grows to -1.4 to -6.3 m/s.
- That same displacement loss had also cancelled the lasting sign-following part on the old
  metric. On the new measures about a tenth of a one-step edit (7-18%) is still there at 5 days,
  with the edit's sign, in every run. So #6's "lasting balanced remnant" stands, at ~10% of the
  edit rather than the -1.3 m/s first quoted, and #28's "gone within ~3 days" is revised.
- The 2-3 day e-folding of the bulk of the edit (#28) is unchanged.

Outputs: the rollout jsonls above (with the new keys), `results/rollout_277_prev.jsonl` (old copy),
`results/summ_rollouts.json`, `figures/rollouts_compare_jet_features.png` (now with own-jet lines).


## Forecast impact of the first-step water loss, and a simple fix (2026-10-28)

    python scripts/forecast_impact.py 2020-01 12     # 20 inits (days 21-25, every 6 h) x 4 conditions x 12 steps, ~200 s
    python scripts/forecast_impact.py 2020-07 12

Conditions: base (ERA5 start); own_start (state at t = GraphCast's own 6 h forecast from
(t-12, t-6)); fix_global (step-1 q rescaled by one factor so global water at t+6 = at t);
fix_band (same per 10-degree band). Means over 20 inits, leads 6 / 12 / 24 / 48 / 72 h:

| | Jan base | Jan fix_global | Jan own_start | Jul base | Jul fix_global | Jul own_start |
|---|---|---|---|---|---|---|
| global water bias (%) | -0.31 / -0.40 / -0.39 / -0.31 / -0.28 | +0.05 / -0.12 / -0.20 / -0.18 / -0.19 | -0.40 / -0.40 / -0.36 / -0.29 / -0.26 | -0.20 / -0.22 / -0.11 / +0.15 / +0.38 | -0.02 / -0.07 / -0.01 / +0.22 / +0.44 | -0.22 / -0.16 / -0.04 / +0.23 / +0.45 |
| TCWV RMSE (kg/m2) | 0.97 / 1.33 / 1.79 / 2.44 / 3.00 | 0.97 / 1.33 / 1.79 / 2.44 / 3.00 | 1.33 / 1.58 / 1.97 / 2.59 / 3.16 | 0.99 / 1.33 / 1.72 / 2.34 / 2.90 | same | 1.33 / 1.54 / 1.89 / 2.48 / 3.04 |
| TCWV bias (kg/m2) | -0.075 / -0.098 / -0.095 / -0.074 / -0.067 | +0.012 / -0.030 / -0.048 / -0.043 / -0.045 | | -0.055 / -0.060 / -0.030 / +0.042 / +0.103 | -0.005 / -0.020 / -0.003 / +0.061 / +0.120 | |
| 6 h precip bias (mm) | +0.064 / +0.088 / +0.047 / +0.025 / +0.022 | +0.064 / +0.093 / +0.056 / +0.028 / +0.022 | | +0.068 / +0.091 / +0.055 / +0.036 / +0.030 | ~same | |
| z500 RMSE (gpm) | 2.44 / 3.16 / 4.48 / 8.13 / 13.07 | 2.44 / 3.16 / 4.47 / 8.13 / 13.04 | 3.17 / 3.78 / 5.23 / 9.29 / 14.62 | 2.57 / 3.38 / 4.93 / 8.89 / 14.14 | ~same | 3.38 / 4.12 / 5.85 / 10.19 / 15.97 |

q850, precipitation and T850 RMSE: fixes within ±0.3% of base at every lead; own_start worse
throughout (about one 6 h lead behind). The TCWV RMSE is ~90% small-scale (sigma 5 deg split) at
every lead, and the fixes don't change either part. fix_band is no better than fix_global.

Reading:
- The loss doesn't matter for skill (bias ~1/13 of RMSE at 6 h). It matters for water budgets
  and conservation diagnostics, where a one-factor fix at step 1 removes most of it for free.
- After step 1 GraphCast_small gains water against ERA5: +0.12% from 12 h to 72 h in
  January, +0.6% in July (overtaking ERA5 by 48 h). That is the long-rollout gain PhysMetrics
  reports for full GraphCast, here following our first-step loss, and it's seasonal. In July the
  fix makes the day-2-3 bias worse, so a fix should target the first step only and be
  checked against the gain.
- Step-1 precipitation exceeds ERA5's by about the water lost (+0.06-0.09 mm per 6 h vs TCWV bias
  -0.06 to -0.08 kg/m2). Possibly coincidence; ERA5 precipitation comes from short forecasts.

## GPU-rental scoping for the full and operational models (2026-10-28; not rented)

- Memory: full GraphCast 0.25 deg inference is reported at ~24-32 GB (community estimate, not
  official), so it won't fit the 16 GB 5080. An 80 GB A100/H100 is comfortable. GraphCast_operational
  (0.25 deg, 13 levels, ERA5 1979-2017 then fine-tuned on HRES 2016-2021, no precipitation input) is in
  the same class. A one-step memory test of GraphCast_operational on the 5080 is free and worth trying first.
- Price: H100 80 GB about $2-3/h on demand (RunPod lists $1.99/h).
- Work per model and month (the core water tests: deficit, skip/var/q-level swaps, perturbation shapes,
  forecast impact) is ~3,000 model steps, about 1-2 GPU-hours at ~1-2 s/step plus data loading.
- Data: 0.25 deg inputs are ~0.35 GB per time for 13 levels and ~1 GB for 37 levels, so a month
  at 6 h is ~45-120 GB. Stream from WeatherBench-2 on the rented machine rather than downloading here
  (the 50 GB local limit stays). HRES analyses for the operational model are also in WeatherBench-2.
- Plan: full model x {Jan, Jul 2020} + operational model (HRES start) x {Jan, Jul 2020} + full model
  x {Jan, Jul} of two more years = 8 model-months, ~10-20 GPU-hours including setup: roughly $25-60.


## Local test: do the 0.25-degree models fit on the 5080? (2026-10-28) No.

Downloaded (anonymous HTTPS from gs://dm_graphcast, 4.2 GB in all) to `data/graphcast_bucket/`:
`params/GraphCast_operational.npz` (144 MB; "ERA5-HRES 1979-2021, 0.25, 13 levels, mesh 2to6,
precipitation output only"), `params/GraphCast_full37.npz` (146 MB; "ERA5 1979-2017, 0.25, 37 levels,
mesh 2to6"), `dataset/source-hres_date-2022-01-01_res-0.25_levels-13_steps-01.nc` (1.05 GB) and
`dataset/source-era5_date-2022-01-01_res-0.25_levels-37_steps-01.nc` (2.85 GB).

    python scripts/memtest_025.py GraphCast_operational.npz source-hres_date-2022-01-01_res-0.25_levels-13_steps-01.nc
    python scripts/memtest_025.py GraphCast_full37.npz source-era5_date-2022-01-01_res-0.25_levels-37_steps-01.nc

Same bf16, normalised one-step predictor as GraphCast_small. Results in `results/memtest_025.jsonl`:

| setting | operational (13 lev) | full (37 lev) |
|---|---|---|
| default (JAX limit 12.8 GB) | OOM in XLA autotuning (4.65 GB scratch) | same |
| autotuning off, mem fraction 0.97 (limit 16.6 GB) | OOM: one 12.87 GB temp buffer | same |

Both models have ~36 M parameters; the memory goes on the 1-million-point grid's encoder/decoder
edges, not the weights. A single step needs ~13 GB of scratch on top of weights, inputs and outputs,
so plan on a 40-48 GB card at least (A100 40 GB, L40S 48 GB); an 80 GB card leaves room for the
swap/hook experiments, which hold two runs' latents. Chunking the grid edges would cut this, but
that's model surgery; renting is cheaper. The downloaded files can be reused on the rented machine
or deleted (4.2 GB).


## Rental prep: scripts for any GraphCast grid (2026-10-31)

**Model switch.** `gc_common.py` reads `GC_MODEL` (default `small`):

| GC_MODEL | checkpoint | data stream | grid | mesh nodes | results tag |
|---|---|---|---|---|---|
| small | GraphCast_small.npz | data/era5_1deg_stream (ERA5, stride 4) | 181 x 360 | 10,242 | (none) |
| full37 | GraphCast_full37.npz | data/era5_025_37_stream (ERA5 full_37 store) | 721 x 1440 | 40,962 | _full37 |
| operational | GraphCast_operational.npz | data/hres_025_stream (WB2 hres_t0 analyses; solar forcing and statics from ERA5) | 721 x 1440 | 40,962 | _operational |

It exports `NLAT, NLON, RES, LAT1D, N_MESH, RTAG`. `water_deficit.py`, `grid_skip_test.py`,
`var_swap_test.py`, `qlevel_swap.py`, `perturb_shapes.py`, `forecast_impact.py` and `fetch_era5_month.py`
now use them. Smoothing scales are in degrees (sigma 5 deg = 5/RES grid points), and outputs carry RTAG.
1-degree originals are in `backup_1deg_scripts/`. `mesh_latlon_mesh6.npy` was made with
`GC_MODEL=full37 python scripts/mesh_coords.py`.

**Data sources (WeatherBench-2, anonymous reads, so no download charge to us):**
- ERA5 37 levels: `datasets/era5/1959-2022-full_37-6h-0p25deg-chunk-1.zarr-v2`, ~1 GB per time
- HRES t0: `datasets/hres_t0/forecasts_t0_analysis_2016-2022-6h-0p25deg-chunk-1.zarr`, 349 MB per time.
  It has all model variables (incl. total_precipitation_6hr) except `toa_incident_solar_radiation`,
  which is taken from ERA5 on the same grid.

`check_stream.py` (CPU) confirms that a fetched HRES time builds the operational model's exact
inputs, targets and forcings, with no NaNs. Global water at 2020-01-21T06: HRES 1.2526e16 kg vs
ERA5 (1 deg subsample) 1.2484e16 kg, i.e. HRES is ~0.3% moister. Keep this in mind for the control.

**Regression.** Reran all six water scripts with `GC_MODEL=small` for 2020-01 and compared them with
the pre-patch results (kept in `results/pre_grid_patch/`; `compare_results.py`, `headline` checks):

- Drying A: -0.2982 vs -0.2983 (se 0.014). C: -0.0929 vs -0.0928.
- Grid-swap gap removed: 1.241 vs 1.240. q-only: 1.229 vs 1.231.
- Perturbation q850 kept: d 0.293/0.293, large 0.743/0.743, weather 0.670/0.669.
- Water deficit: model step change -3.6345e13 vs -3.6323e13 kg.
- Forecast impact at 6 h: identical; at 72 h within 0.2%.
- Per-row values differ slightly: GPU bf16 run-to-run noise, not the patch.
- perturb_shapes' d_small "water kept" swings (-25 vs +42) because d_small has ~no net water.
  It's an ill-conditioned ratio; don't quote it.

**Pod files** (`scripts/pod/`):
- `make_bundle.sh` (run here): writes `~/graphcast-interp/pod_bundle.tar.gz` (403 MB) with our
  scripts, pinned package versions (`pod_stage/requirements_jax.txt`), repo commits, the three
  checkpoints, stats and mesh files.
- `pod_setup.sh` (on the pod): uv, a Python 3.12 venv with the same versions, graphcast and
  PhysMetrics.Weather at the same commits, then a GPU check.
- `phase1.sh` (on the pod): for `operational` then `full37` (env `MODELS`, `MONTH` override), it
  fetches the month and runs the six water tests. Logs go to `logs/p1_*`. Resumable.

**SSH key:** `~/.ssh/runpod_ed25519` (no passphrase, so runs can be unattended; it's only for
the rented machine). Public half, for RunPod Settings → SSH Public Keys:
`ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMUT9eLJsFjedV1DW3R2mp2tdc/DAQVBQ203sSdY5QLG graphcast-interp-runpod`

**On the day:**
1. Charlie starts the pod (A100/H100 80 GB, on-demand, RunPod PyTorch template, 50 GB container
   + 300 GB volume) and sends the `ssh root@IP -p PORT` line.
2. `scp -P PORT -i ~/.ssh/runpod_ed25519 pod_bundle.tar.gz root@IP:~` and unpack into `~/graphcast-interp`.
3. Run `bash scripts/pod/pod_setup.sh`, then `nohup bash scripts/pod/phase1.sh &`.
4. Copy `results/*_operational*`, `results/*_full37*` and `logs/p1_*` back, then terminate the pod.


## Hakim & Masanam-style jet disturbance, read through the SAE (2026-11-02)

H&M (2309.10867), checked in the paper: DJF-mean background; model run as
x(t+1) = N(x(t)) - [N(x_bar) - x_bar] so the mean is steady; anomaly = every field (13 levels plus
surface) regressed onto standardized z500 at 40N 150E, Gaspari-Cohn taper L = 2000 km; a trough
gives a downstream surface cyclone by day 2, a packet reaching western North America by days 3-4,
fronts and polar lows. Pangu-Weather.

Ours (`hm_jet_perturbation.py`, `plot_hm_jet.py`):
- Background is the 2020-01 (or 2020-07) mean of our 1 deg stream (124 times; one month, not a
  multi-year DJF). It's used for both input times, with the drift correction recomputed every
  step under that step's solar forcing (dates from the 15th).
- Anomaly per H&M on all state fields except precipitation (vertical velocity included, since
  GraphCast takes it). One index s.d. = 83 gpm at the point in January.
- Amplitudes -2, -1, +1. The Jan + Jul layer-12 SAE is spliced in (error-preserving); codes are
  read for the perturbed and background runs.
- Ablations at a = -1 switch a feature off in both runs (correction consistent): 2788, 325, 2795
  and control 1535.

    GC_MODEL=small python scripts/hm_jet_perturbation.py sae/2020-01+2020-07_layer0012_k32_lat4096 2020-01 40 150 20
    GC_MODEL=small python scripts/hm_jet_perturbation.py sae/2020-01+2020-07_layer0012_k32_lat4096 2020-07 -40 150 20
    python scripts/plot_hm_jet.py 2020-01 40 150 2788      # .venv-sae
    python scripts/plot_hm_jet.py 2020-07 -40 150 2795

~6 min per month. Results: `results/hm_jet_2020-01_40_150*`, `results/hm_jet_2020-07_-40_150*`,
`figures/hm_jet_*.png`.

Feature readout, encoded initial state. Corr of activation change with |V250| change over the
hemisphere's mesh nodes; rank among 4096 features:

| case | a = -2 | a = -1 | a = +1 | wrong-hemisphere jet feature | control 1535 |
|---|---|---|---|---|---|
| Jan NH, 2788 | 0.74 (1) | 0.77 (1) | 0.70 (1) | 2795: 0.00 | 0.01-0.07 |
| Jan NH, 325 | 0.59 (2) | 0.58 (3) | 0.61 (3) | | |
| Jul SH, 2795 | 0.82 (1) | 0.83 (1) | 0.74 (1) | 2788: 0.00 | 0.05-0.12 |

Other top features: 3324, 2158, 1700 (Jan); 3039, 189 (Jul). 2795 keeps corr 0.5-0.8 with the
evolving jet change to day 5.

Evolution at a = -1 (hemisphere of the disturbance):

| | day 1 | day 2 | day 3 | day 4 | day 5 |
|---|---|---|---|---|---|
| Jan z500 energy (gpm^2): unedited | 28 | 37 | 55 | 61 | 71 |
| 2788 off | 18 | 18 | 18 | 17 | 30 |
| 325 off | 25 | 27 | 34 | 39 | 51 |
| 2795 off / control off | 28 / 28 | 36 / 36 | 55 / 55 | 61 / 62 | 71 / 72 |
| Jan MSLP min (hPa): unedited / 2788 off | -6.1 / -4.9 | -9.7 / -7.2 | -13.2 / -8.8 | -15.4 / -10.1 | -14.3 / -13.9 |
| Jul z500 energy: unedited / 2795 off / others | 18 / 12 / 18 | 20 / 10 / 20 | 24 / 10 / 24 | 27 / 12 / 27-28 | 31 / 17 / 31-32 |

Reading:
- GraphCast_small reproduces H&M's development (cyclone east of the trough, packet to North
  America). The July SH case develops less, as H&M also found for summer, but this is SH winter.
  Our one-month background is a likely factor.
- The jet features read a physical jet change in the input, unprompted, better than any other
  feature, with the right sign whichever way the disturbance goes. This is evidence from the
  physics side, independent of dictionary edits.
- The disturbance's growth and downstream spread depend on the jet feature of its own hemisphere,
  consistent with the jet acting as a waveguide for the packet. The wrong-hemisphere feature and
  the control have no effect.
- Caveats: one-month backgrounds; GraphCast_small only; ablation removes the feature everywhere
  at every step.


## Matryoshka SAE on Jan + Jul layer 12 (2026-11-03)

`train_sae.py 12 2020-01+2020-07 200e6 matryoshka`: the same top-k SAE (4096 features, k = 32,
200 M tokens). The MSE term is the mean over prefixes {128, 512, 1024, 2048, 4096} of
MSE(b_pre + code[:, :m] D[:m], x_norm), as in Bussmann et al. and Mathai et al. 2610.07583. Saved to
`sae/2020-01+2020-07_layer0012_k32_lat4096_mat/`. 698 s; 0 dead; 4094 fire on validation.
`evaluate()` now also reports the FVU of each prefix. New: `compare_splitting.py`.

    python scripts/train_sae.py 12 2020-01+2020-07 200e6 matryoshka      # .venv-sae
    python scripts/export_sae.py sae/..._mat; python scripts/feature_fields.py sae/..._mat 2020-01 (and 2020-07)
    python scripts/jet_features.py sae/..._mat sae/2020-01+2020-07_layer0012_k32_lat4096 2795   (and 2788)
    python scripts/compare_splitting.py sae/2020-01+2020-07_layer0012_k32_lat4096 sae/..._mat

Validation FVU by prefix: 128: 0.220, 512: 0.155, 1024: 0.135, 2048: 0.122, 4096: 0.113 (standard: 0.117).

Jet tracking (|V250| anomaly corr within the hemisphere). "Groups" is the prefix each top
feature falls in.

| | standard: top 5 | n > 0.2 / > 0.3 | R² top 1/3/10 | Matryoshka: top 5 (groups) | n > 0.2 / > 0.3 | R² top 1/3/10 |
|---|---|---|---|---|---|---|
| Jan NH | 325 .58, 2788 .42, 262, 2215, 3189 | 7 / 2 | .34/.48/.55 | 55 .57, 42 .50, 46 .37, 126 .31, 390 (128,128,128,128,512) | 5 / 4 | .33/.47/.60 |
| Jan SH | 2795 .62, 3254 .28, 2965, 867, 3748 | 12 / 1 | .39/.43/.56 | 55 .59, 42 .57, 20 .40, 429 .30, 9 .30 (128,128,128,512,128) | 7 / 4 | .35/.53/.65 |
| Jul NH | 2788 .41, 3189 .29, 2102, 262, 4043 | 7 / 1 | .17/.30/.46 | 55 .49, 42 .37, 125, 40, 567 (128,128,128,128,1024) | 6 / 2 | .24/.36/.54 |
| Jul SH | 2795 .66, 3254 .27, 2710, 867, 3039 | 10 / 1 | .43/.47/.54 | 55 .63, 42 .56, 20 .38, 477 .37, 9 .31 (128,128,128,512,128) | 7 / 6 | .40/.58/.65 |

Matches by decoder cosine: standard 2795 -> 55 (0.62), 42 (0.46), 20 (0.44); standard 2788 -> 42 (0.73),
110 (0.47), 9 (0.39). 55 and 42 are dense (37-48% of points) and active in both hemispheres (e.g. 55:
41% NH / 31% SH in January, 18% / 74% in July). Features 20 and 9 are SH-only, 46 and 126 NH-only.

Reading:
- The jet is one of the dictionary's most important concepts: its best features are at indices 42
  and 55, inside the first 128. It's organised as a general jet shared by both hemispheres, refined
  by hemisphere-specific features, which is the kind of concept relation Mathai et al. report for
  atmospheric rivers. The standard dictionary showed no shared jet feature.
- Splitting doesn't shrink (2-6 features pass corr 0.3, vs 1-2), but the jet is packed into fewer
  top features: the top 3 explain 0.36-0.58 of the jet's day-to-day variance vs 0.30-0.48.
- Caveat: 55 and 42 are dense and may partly encode general flow strength. They need the
  splice-and-ablate and Hakim-Masanam tests, as done for 2788/2795, before they count as jet features.


## Matryoshka features 55 and 42: splice-and-ablate and the Hakim-Masanam test (2026-11-03)

Outputs from a Matryoshka SAE now get `_mat` appended (intervene, feature_season, rollout_balance,
hm_jet). `intervene.py` uses as many controls as the widest window allows. For 55/42 that is the
widest window (density 0.25-4x, |corr| < 0.05; 26 candidates; controls 71, 94, 59, 57, 41, 0, 97,
47, 38, 4). `hm_jet_perturbation.py` takes `[ablate list] [also-track list]`; `plot_hm_jet.py`
takes `[primary] [sae tag]`.

    MAT=sae/2020-01+2020-07_layer0012_k32_lat4096_mat
    python scripts/intervene.py $MAT 55 2020-01   # and 2020-07; and 42
    python scripts/feature_season.py $MAT 55      # .venv-sae; and 42
    python scripts/hm_jet_perturbation.py $MAT 2020-01 40 150 20 55,42,46,71 20,9,126
    python scripts/hm_jet_perturbation.py $MAT 2020-07 -40 150 20 55,42,20,71 9,46,126

Splice-and-ablate (mean delta|V250| after one step, m/s):

| | coverage NH/SH jet | x0 whole NH / SH jet | x0.5 / x2 / x4 (NH footprint) | elsewhere | rms dz500 (x0) |
|---|---|---|---|---|---|
| 55 Jan | 87 / 90% | -14.8 / -10.5 | -8.7 / +17.3 / +37.6 | -0.13 | 0.63 |
| 55 Jul | 73 / 95% | -7.7 / -14.0 | -5.2 / +10.6 / +28.1 | -0.11 | 0.53 |
| 42 Jan | 90 / 95% | -6.6 / -6.6 | -3.7 / +7.5 / +20.7 | -0.07 | 2.03 |
| 42 Jul | 78 / 93% | -4.0 / -6.2 | -2.5 / +5.1 / +14.8 | -0.05 | 1.72 |
| controls (x0, max) | | NH 0.13-0.20, SH 0.38-0.43 | | | |

Hakim-Masanam readout (encoded initial state; rank of 4096 by corr with |V250| change):
- Jan NH: a = -2/-1: 42 rank 1 (0.52/0.59), 55 rank 14/7. a = +1: 55 rank 1 (0.68), 42 rank 2 (0.66).
  NH-only 126 rank 5-7; SH-only 20/9 ~2000; control 71 ~3700.
- Jul SH: a = -2/-1: 42 rank 1/2 (0.87/0.82), 55 rank 3, SH-only 9 rank 4, 20 rank 5/11.
  a = +1: 55 rank 1 (0.69), 42 rank 3. NH-only 46/126 > 1300; control 71 > 4000.

Development at a = -1, z500 anomaly energy (gpm^2) at day 1 / 2 / 3 / 4 / 5:

| | none | 42 off | 55 off | hemisphere-only off (46 NH / 20 SH) | control 71 off |
|---|---|---|---|---|---|
| Jan NH | 28 / 37 / 55 / 61 / 71 | 21 / 18 / 15 / 14 / 20 | 26 / 35 / 53 / 57 / 69 | 28 / 36 / 55 / 62 / 73 | 28 / 37 / 55 / 62 / 72 |
| Jul SH | 18 / 20 / 24 / 27 / 32 | 10 / 6 / 4 / 2.5 / 1.9 | 17 / 19 / 22 / 26 / 34 | 17 / 18 / 22 / 26 / 32 | 18 / 20 / 25 / 29 / 33 |

MSLP minimum day 4: Jan NH -15.4 (none) vs -8.1 (42 off); Jul SH -5.1 vs -2.0.

Reading:
- 42 is a single jet feature for both hemispheres. It reads a jet trough best and carries the
  disturbance's growth; switching it off stops more than switching off 2788 (NH) or 2795 (SH) did
  in the standard dictionary.
- 55 has the largest direct effect on jet speed of any feature, and it reads ridges (jet
  strengthening) best, but the disturbance's growth doesn't depend on it. Its edit is a wind change
  with almost no height change, i.e. unbalanced at first (cf. #5). A plausible reading: it encodes jet
  strength or the mean jet, not the waveguide dynamics. Untested.
- Caveat: these controls are drawn from a wider window than before, and the SH controls move the
  jet by up to 0.4 m/s, still ~15-35x smaller than 55/42.


## Seeds and layers: does the jet feature recur? (2026-11-03)

`train_sae.py` takes a seed as the 5th arg (`torch.manual_seed`, stream seed `epoch + 1000*seed`;
save dir gets `_s<seed>`). `hm_jet_perturbation.py` tags outputs `_mat[_L<layer>][_s<seed>]`.
July layers 8 and 16 were dumped (January already existed). 200e6 tokens each.

    python scripts/train_sae.py 12 2020-01+2020-07 200e6 matryoshka 1   # and seed 2; layers 8, 16 seed 1
    python scripts/export_sae.py ...; python scripts/feature_fields.py <sae> 2020-01   # and 2020-07
    python scripts/robust_jet.py $MAT 42,55 $MAT <new sae dirs>        # .venv-sae
    python scripts/hm_jet_perturbation.py <sae> 2020-01 40 150 20 <c1>,<c2>,<ctrl>   # and 2020-07 -40 150
    python scripts/summ_robust.py

`robust_jet.py`: for each SAE, the shared candidates are the 2 features with the highest minimum
|V250| anomaly corr over (Jan, Jul) x (NH, SH). Control: max |corr| < 0.03, density 0.5-2x. For
layer-12 SAEs, it also gives the closest features to ref 42/55 by decoder cosine.

| SAE | val FVU (first 128) | shared candidates (min corr) | closest to ref 42 / 55 |
|---|---|---|---|
| L12 ref | 0.113 (0.22) | 55 (0.49), 42 (0.37) | - |
| L12 s1 | 0.113 (0.221) | 24 (0.47), 40 (0.32) | 24 (0.91) / 40 (0.91) |
| L12 s2 | 0.113 (0.224) | 126 (0.62), 451 (0.06, junk) | 41 (0.67), 126 (0.63) / 126 (0.81) |
| L8 s1 | 0.103 (0.208) | 40 (0.52), 83 (0.21); SH best 37 | - |
| L16 s1 | 0.169 (0.306) | 83 (0.53), 11 (0.20) | - |

Hakim-Masanam: rank of 4096 at reading the initial jet change (trough a = -1 / ridge a = +1), and
z500 energy at day 2 / 5, a = -1:

| SAE | NH Jan ranks | NH Jan energy: none; off | SH Jul ranks | SH Jul energy: none; off |
|---|---|---|---|---|
| L12 s1 | 24: 1/1; 40: 19/8; ctrl 103: 147/79 | 37/72; 24: 19/21; 40: 37/71; ctrl 36/68 | 24: 2/2; 40: 7/4; ctrl 109/25 | 20/32; 24: 11/11; 40: 20/31; ctrl 20/31 |
| L12 s2 | 126: 2/1; 451 ~530; ctrl 72 >1600 | 37/72; 126: 19/28; 451: 36/72; ctrl 36/73 | 126: 1/1; ctrl 72: 4082/93 | 20/32; 126: 11/13; 451: 19/32; ctrl 24/36 |
| L8 s1 | 40: 6/3; 83: 5/8; ctrl 70: 3987/23 | 36/72; 40: 36/69; 83: 30/57; ctrl 37/72 | 40: 3/2; 83: 67/18 | 20/32; 40: 19/29; 83: 18/30; ctrl 20/32 |
| L16 s1 | 83: 2/1; 11: 4079/31; ctrl 111 ~4000 | 37/73; 83: 17/23; 11: 36/69; ctrl 36/70 | 83: 1/1; 11: 9/7 | 20/32; 83: 7/6; 11: 21/34; ctrl 20/32 |

Reading:
- Layer 12: across three seeds there is always one feature that best reads the disturbance in both
  hemispheres and that the disturbance's growth needs. In the reference and seed 1 a separate
  jet-speed feature (55 / 40) exists and is not needed. In seed 2 the two roles share one feature.
  The suppression is weaker for seeds 1 and 2 than for ref 42 (SH day 5: 11-13 vs 2).
- Layer 16: the same, strongly (SH 6 vs 32).
- Layer 8: the jet is read (40 rank 2-6), but no single feature carries the growth. The largest
  effect is 83 in the NH (57 vs 72). The role forms between layers 8 and 12 (not localised further).
- Caveats: one seed per layer at 8 and 16. Candidates are picked by correlation, so at layer 8 a
  feature that carries the growth but isn't jet-correlated would be missed. The seed-2 SH control
  raised energy 32 -> 36, the largest control effect so far.


## Ten-year seasonal background for the Hakim-Masanam test (2026-11-03/04)

H&M use a DJF climatology; we had used one month. `season_samples.py djf|jja` lists 80 times: ten
seasons (DJF 2010/11-2019/20, JJA 2011-2020), 8 dates each about 11 days apart (beyond synoptic
decorrelation), with the hour cycling through 00/06/12/18. `fetch_era5_month.py` takes `times:` plus `STREAM_OUT`,
and the samples go to `data/era5_1deg_djf2010-2019` and `data/era5_1deg_jja2011-2020`. Download
is 237 MB per time (the 0.25 deg chunks are fetched whole), ~38 GB in total. `hm_jet_perturbation.py`
with month `djf2010-2019` / `jja2011-2020` builds x_bar and the regression from those samples; the
forcing dates still run from 2020-01-15 / 2020-07-15. The first fetch was cut off at 44 of 80 DJF
times when the session ended; the rerun resumed it.

    T=$(python scripts/season_samples.py djf); STREAM_OUT=data/era5_1deg_djf2010-2019 python scripts/fetch_era5_month.py "$T"
    python scripts/hm_jet_perturbation.py $MAT djf2010-2019 40 150 20 55,42,46,71 20,9,126   # and jja2011-2020 -40 150; std, s1, L16
    python scripts/hm_bg_compare.py '""' _mat _mat_s1 _mat_L16_s1     # -> results/hm_bg_compare.{json,txt}

z500 anomaly energy at day 5, a = -1 (one month -> ten-year background):

| SAE | NH none | NH feature off | SH none | SH feature off | others off (NH / SH) |
|---|---|---|---|---|---|
| standard | 71 -> 107 | 2788: 31 -> 37 | 32 -> 40 | 2795: 17 -> 9 | 325: 51 -> 49; 2795 / 2788 and ctrl 1535 within 3% |
| Matryoshka | 71 -> 108 | 42: 20 -> 17 | 32 -> 40 | 42: 1.9 -> 2.6 | 55: 69 -> 77 / 34 -> 32; 46: 98; 20: 29; ctrl 71 no change |
| seed 1 | 72 -> 110 | 24: 21 -> 23 | 32 -> 40 | 24: 11 -> 4.7 | 40: 101 / 40; ctrl 103: 101 / 40 |
| layer 16 | 73 -> 109 | 83: 23 -> 23 | 32 -> 40 | 83: 6 -> 4.4 | 11: 99 / 43; ctrl 111: 103 / 39 |

Readout ranks at the first step (ten-year background): 2788 2/1 (trough/ridge), 2795 1/1;
42 1/1 in both hemispheres; 24 1/1; 83 3/1 NH, 1/1 SH. With the climatological background, 55
falls to rank 4070 for the NH trough (3 for the ridge).

Reading:
- Every one-month result carries over. The background mainly makes the disturbance grow larger.
  The fraction of growth removed by the key feature is the same or larger (Matryoshka NH: 84% of
  day-5 energy removed vs 72%).
- The jet-speed feature 55 and the SH-only feature 20 now matter partially (25-30% less energy at
  day 5). The clean "55 not needed" statement in #33 is specific to the one-month background; the
  ranking (42 >> 55 > hemisphere-only > control) holds.


## More sites, matched controls, eddy fluxes, layers 8/10/16 (2026-11-17)

Ran when the GPU was free (a `jlens` job held it until 20:36), all with the ten-year backgrounds.
- `hm_jet_perturbation.py` now records the disturbance's eddy terms per step: area means over 20-70
  deg of its hemisphere of poleward v'T' at 850 and 500 hPa, poleward u'v' at 250 hPa, and KE at 250
  and 850 hPa (anomaly = state - x_bar). `HM_TAG` appends to the output name.
- `robust_jet.py` also lists up to 5 more controls from the same window ("controls"). For the
  reference Matryoshka dictionary the window held only 3 features (85, 0, 58).
- `hm_summary.py <stems>` -> results/hm_summary.json, results/p_summary.txt.
- `feature_impact.py <sae> <feats> <month> 48`: one-step ablation from real states (16 inits per
  month). Records the edit norm at the layer, jet / off-jet d|V250|, and rms dz500, dT850, d|V250|
  by band.
- New SAEs: layer 10 seed 1, layer 8 seed 2, layer 16 seed 2 (Matryoshka, Jan+Jul, 200e6 tokens);
  layer 10 Jan/Jul activations dumped (`dump_month.py 2020-01 10`).
- Pipeline: scratchpad `gpu.sh` (waits for < 3 GB GPU use) and `impact.sh`.

Day-5 z500 anomaly energy at a = -1 (none / feature off):

| site | Matryoshka 42 | 55 | hemisphere-only (46 NH / 20 SH) | ctrl 71 | standard: 2788 / 2795 | 325 | ctrl 1535 |
|---|---|---|---|---|---|---|---|
| 40N 150E | 108 / 17 | 76 | 100 | 107 | 109 / 37 | 49 | 109 |
| 40N 60W | 41 / 12 | 22.5 | 37 | 41 | 41 / 17.6 | 22.9 | 40.5 |
| 30N 60E | 12.7 / 4.2 | 7.6 | 11.0 | 12.9 | 13.2 / 9.3 | 8.6 | 12.6 |
| 40S 150E | 39 / 2.4 | 31 | 28 | 40 | 40 / 8.1 | 39.5 | 39.5 |
| 45S 60E | 47 / 4.4 | 40 | 30 | 48 | 48 / 13.3 | 47.6 | 46.7 |
| 45S 90W | 102 / 28 | 91 | 95 | 101 | 102 / 46 | 102 | 103 |

(standard SH rows: the 2795 column; 2788 off changes nothing in the SH.) Ranks for a trough: 42 is
1 at every site. In the standard dictionary, 325 is 1 at 40N 60W and 30N 60E (2788 3 and 6) and
2795 is 1 at all SH sites. At 40N 60W and 45S 60E the unedited disturbance's energy falls over the
5 days rather than growing.

Matched controls for 42 (40N 150E / 40S 150E, day-5 energy): none 109 / 40; 42 off 16 / 2.5;
85 off 103 / 39; 0 off 61 / 19; 58 off 103.5 / 45.5.

One-step ablation, month means (Jan; Jul similar). Columns: edit norm at the layer; fraction of
nodes active; d|V250| on the jet / off it (m/s); rms dz500 global / 20-70N / tropics / 20-70S (gpm);
rms d|V250| tropics:

| feature | edit | active | jet / off | dz500 glob / NH / trop / SH | dws trop |
|---|---|---|---|---|---|
| 42 | 2.18 | 0.46 | -6.5 / -1.0 | 2.0 / 2.8 / 0.7 / 2.2 | 1.3 |
| 55 | 2.17 | 0.48 | -13.6 / -3.0 | 0.6 / 0.8 / 0.4 / 0.6 | 7.3 |
| 0 | 1.32 | 0.34 | -0.16 / -0.07 | 0.9 / 1.2 / 0.3 / 0.9 | 0.17 |
| 85 | 0.70 | 0.27 | 0.0 / 0.0 | 0.25 | 0.09 |
| 58 | 1.22 | 0.34 | 0.0 / 0.0 | 8.7 / 6.1 / 13.0 / 5.1 | 0.24 |
| 2788 / 2795 / 325 | 0.65 / 0.36 / 0.36 | 0.17 / 0.11 / 0.11 | -2.7 / -3.2 / -3.4 | 1.6 / 3.2 / 1.2 | 0.2-0.25 |
| L8 s2 126 / 68 | 2.85 / 1.78 | 0.55 / 0.43 | -20.0 / -0.18 | 1.3 / 11.8 | 7.1 / 0.17 |

Eddy terms, NH 40N 150E, days 1 / 3 / 5 (none vs 42 off vs 0 off):
- vT850: 0.17/0.23/0.07 vs 0.12/0.13/0.12 vs 0.10/0.014/0.022 K m/s
- uv250: 0.37/0.68/0.70 vs 0.10/0.08/0.07 vs 0.24/0.42/0.09 m2/s2
- ke250: 1.05/2.25/3.02 vs 0.59/0.81/0.58 vs 0.87/1.30/1.30
SH 40S 150E: vT850 0.055/0.09/0.17 vs 0.032/0.019/0.026 (42 off); uv250 0.23/0.20/0.31 vs
0.23/0.13/0.06.

New SAEs (shared candidates by min |V250| corr; H&M at the Pacific sites, day-5 energy none / off):

| SAE | val FVU | candidates (min corr) | NH off | SH off | control |
|---|---|---|---|---|---|
| L10 s1 | 0.105 | 38 (0.61), 25 (0.13) | 38: 109 / 48; 25: 109 | 38: 39 / 21.5; 25: 39.5 | 111: no effect |
| L8 s2 | 0.103 | 126 (0.66), 68 (0.11) | 126: 109 / 33; 68: 51 | 126: 40 / 8.7; 68: 28 | 105: no effect |
| L16 s2 | 0.169 | 126 (0.59), 106 (0.15) | 126: 107 / 25.5; 106: 90 | 126: 40 / 8.2; 106: 20 | 83: no effect |

Reading:
- The 42 result holds at every site. Its size depends on the site, and so does 55's role.
- Not a size artefact: the largest disruptor (58) does nothing to the disturbance, and 42's
  footprint is in the extratropics (tropical d|V250| 1.3 vs 55's 7.3).
- But a non-jet feature (0 at layer 12, 68 at layer 8 s2) also matters, and acts more on the
  low-level heat flux. What it encodes is untested.
- Layers 8-10: the single-feature result depends on the dictionary (L8 s1 no, L8 s2 yes,
  L10 partial).


## What feature 0 is (2026-11-17)

`feature_probe.py <sae> <feats> <month> [fields]` (.venv-sae) uses the saved codes and samples, at each
init and mesh node: z500, MSLP, T850, T500, thickness, q850, q700, omega700, |V850|, |V250|,
vort850, |grad T850|, t2m, tp6, TOA, v850/500/250, u850, T advection at 850, poleward v, and the
6 h z500/MSLP tendencies. For each, it gives anomaly corr and rank among 4096 features, by region.
Output: results/feature_probe_<month>_<sae tag>.json.

Matryoshka L12, anomaly corr (rank):

| field | 0 Jan NH / SH / trop | 0 Jul NH / SH / trop | 38 Jan NH / SH | 42 Jan NH / SH |
|---|---|---|---|---|
| v850 | +0.69 (1) / +0.71 (2) / +0.51 (2) | +0.69 (1) / +0.74 (2) / +0.62 (1) | -0.68 (2) / -0.72 (1) | +0.14 / +0.04 |
| v500, v250 | +0.45, +0.26 / +0.54, +0.28 | +0.52, +0.25 / +0.56, +0.33 | | |
| u850 | 0.00 / -0.03 | +0.03 / +0.03 | | +0.53 (3) / +0.57 (3) |
| T850 | +0.34 (4) / -0.36 (6) | +0.17 / -0.43 (4) | | +0.05 / +0.01 |
| T adv 850 | +0.23 (4) / -0.24 (3) | +0.11 / -0.27 (3) | | |
| dMSLP 6 h | -0.29 (6) / +0.41 (6) | -0.08 / +0.46 (5) | | |
| omega700 | -0.15 / +0.15 | -0.06 / +0.21 | | |
| grad T850 | -0.05 / +0.02 | | | +0.14 (5) / +0.23 (1) |
| ws250 | -0.01 / +0.01 | | | +0.52 (2) / +0.58 (2) |

Feature 0 is active at all latitudes (density 0.17-0.45 by band) and has no diurnal cycle.

H&M, ten-year backgrounds (HM_TAG=_vwind), day-5 energy and heat flux:

| | NH energy | NH vT850 d1/d3/d5 | SH energy | SH vT850 d1/d3/d5 |
|---|---|---|---|---|
| none | 110 | 0.17 / 0.23 / 0.07 | 40 | 0.055 / 0.089 / 0.17 |
| 0 off (northward) | 61 | 0.10 / 0.014 / 0.024 | 19 | 0.016 / 0.023 / 0.035 |
| 38 off (southward) | 67 | 0.09 / 0.15 / 0.03 | 17 | 0.035 / 0.021 / 0.020 |
| 42 off (jet) | 17 | 0.12 / 0.13 / 0.13 | 2.5 | 0.032 / 0.017 / 0.026 |

Reading: 0 and 38 are the two signs of the low-level meridional wind; a disturbance can't move
heat poleward without them. 42 is a westerly/baroclinic-zone feature. Of the three, switching it
off weakens the disturbance most. For the paper: report the storm as depending on the jet feature
and on the meridional-wind pair, and pick future controls that are also uncorrelated with u, v, T
and z.
