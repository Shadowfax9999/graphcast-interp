# GraphCast interpretability

Looking inside Google DeepMind's GraphCast weather model to ask two questions:

1. **Where does its water (and mass) drift come from?** AI weather models slowly lose quantities the
   real atmosphere conserves. We trace where inside the network GraphCast_small loses water.
2. **Does it represent real weather structures?** Using sparse autoencoders (SAEs) on the processor's
   activations, we look for features for jet streams, fronts and blocking.

Most work uses **GraphCast_small** (1°, 13 levels) on one 16 GB GPU, with January and July 2020.
Results on the full 0.25° models are still to come. This is work in progress, not a paper.

## Where to start

| file | contents |
|---|---|
| `OVERVIEW.md` | plain-language account of the project and what has been found |
| `FINDINGS.md` | numbered findings with status (established / refuted / open) and key numbers |
| `SETUP.md` | the full lab log: environment, exact versions, every command and table |
| `scripts/` | current experiment and plotting scripts (`gc_common.py` holds the shared model setup; `GC_MODEL` picks small / full37 / operational) |
| `backup_1deg_scripts/` | the 1° versions of scripts that were later generalised to 0.25°, kept because earlier results came from them |
| `scripts/pod/` | scripts used to run the 0.25° models on a rented GPU |
| `figures/`, `results/` | plots and small JSON/CSV results. Activations, SAE weights, data and checkpoints are not included (see `.gitignore`) |

## Setup

See `SETUP.md` for the full version. In short (Linux or WSL2, Python 3.12, CUDA 12 GPU):

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

The SAE scripts (`train_sae.py`, `export_sae.py`, `check_sae.py`) use a separate torch environment with
MacMillan's `graphcast-interpretability` installed `--no-deps`; see `SETUP.md`.

Data: the GraphCast checkpoints and normalisation stats come from DeepMind's public bucket
(`gs://dm_graphcast`) and ERA5 / HRES inputs from WeatherBench 2 (`gs://weatherbench2`), both read
anonymously. `scripts/make_era5_sample.py` and `scripts/fetch_era5_month.py` build the inputs.

## Author and AI assistance

Charlie Murray, independent researcher.

The experiments were designed, coded and run with substantial help from Claude (Anthropic), used as
a research assistant through Claude Code. Charlie chose the questions, reviewed the results, and is
responsible for the claims.

## Licence and third-party material

The code in this repository is released under the MIT licence (`LICENSE`).

- **GraphCast** code is Apache-2.0 and its model weights are CC BY-NC-SA 4.0 (Google DeepMind,
  https://github.com/google-deepmind/graphcast). Neither is included here; figures and results derived
  from the model's outputs are shared for non-commercial research.
- **ERA5:** contains modified Copernicus Climate Change Service information (2026). Neither the
  European Commission nor ECMWF is responsible for any use of this information. Accessed via
  WeatherBench 2.
- Related work used or compared against: PhysMetrics.Weather (arXiv 2606.10642), MacMillan &
  Ouellette's GraphCast SAEs (arXiv 2512.24440), Bey's intermediate-decoding, Hakim & Masanam
  (arXiv 2309.10867).
