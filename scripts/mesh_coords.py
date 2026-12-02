"""Save lat/lon of GraphCast_small's finest mesh nodes (the rows of every activation file)."""
import numpy as np
from weathernext.utils import icosahedral_mesh, model_utils
from gc_common import ROOT, load_checkpoint
cfg = load_checkpoint().model_config
mesh = icosahedral_mesh.merge_meshes(icosahedral_mesh.get_hierarchy_of_triangular_meshes_for_sphere(splits=cfg.mesh_size))
phi, theta = model_utils.cartesian_to_spherical(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2])
lat, lon = model_utils.spherical_to_lat_lon(phi=phi, theta=theta)
np.save(f"{ROOT}/data/mesh_latlon_mesh{cfg.mesh_size}.npy", np.stack([lat, lon], 1).astype(np.float32))
print(len(lat), lat.min(), lat.max())
