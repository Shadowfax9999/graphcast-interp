#!/bin/bash
# Run on the rented machine, after copying and unpacking pod_bundle.tar.gz into ~/graphcast-interp.
# Installs uv, a Python 3.12 venv with the same package versions as at home, and the two repos
# at the same commits. Ends with a one-step check of both 0.25 deg models.
set -e
cd ~/graphcast-interp
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r pod_stage/requirements_jax.txt
mkdir -p repos results logs figures
while read name commit; do
  url=$( [ "$name" = graphcast ] && echo https://github.com/google-deepmind/graphcast.git || echo https://github.com/Emmakast/PhysMetrics.Weather.git )
  [ -d repos/$name ] || git clone -q $url repos/$name
  git -C repos/$name checkout -q $commit
  uv pip install --python .venv/bin/python --no-deps -e repos/$name
done < pod_stage/repo_commits.txt
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -c "import jax; print(jax.devices())"
