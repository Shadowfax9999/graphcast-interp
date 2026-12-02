#!/bin/bash
# Run locally (WSL). Packs what the rented machine needs into ~/graphcast-interp/pod_bundle.tar.gz:
# our scripts, pinned package versions, model checkpoints/stats and the mesh-6 coordinates.
# The repos are cloned on the pod at the pinned commits instead of being copied.
set -e
cd ~/graphcast-interp
mkdir -p pod_stage
~/.local/bin/uv pip freeze --python .venv/bin/python | grep -v "^-e " > pod_stage/requirements_jax.txt
( cd repos/graphcast && echo "graphcast $(git rev-parse HEAD)" ) > pod_stage/repo_commits.txt
( cd repos/PhysMetrics.Weather && echo "PhysMetrics.Weather $(git rev-parse HEAD)" ) >> pod_stage/repo_commits.txt
tar czf pod_bundle.tar.gz scripts/*.py scripts/pod pod_stage \
  data/graphcast_bucket/params/GraphCast_full37.npz data/graphcast_bucket/params/GraphCast_operational.npz \
  data/graphcast_bucket/params/GraphCast_small.npz data/graphcast_bucket/stats data/mesh_latlon_mesh6.npy data/mesh_latlon_mesh5.npy
rm -r pod_stage
ls -la pod_bundle.tar.gz
