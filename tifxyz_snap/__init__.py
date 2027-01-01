"""tifxyz-snap: Pure-CPU sub-voxel surface refinement & cross-scan 3D transfer for VC3D `.tifxyz` meshes."""

from .io import read_tifxyz, write_tifxyz
from .refine import (
    compute_mesh_normals_3d,
    extract_slab_sparse_trilinear,
    refine_tifxyz_mesh,
    sample_zarr_sparse_trilinear,
)
from .transfer import (
    build_similarity_matrix,
    load_transform_json,
    register_volumes_3d,
    save_transform_json,
    sheet_identity_lock,
    transfer_tifxyz_mesh,
    transform_zyx,
)

__all__ = [
    "read_tifxyz",
    "write_tifxyz",
    "compute_mesh_normals_3d",
    "sample_zarr_sparse_trilinear",
    "extract_slab_sparse_trilinear",
    "refine_tifxyz_mesh",
    "build_similarity_matrix",
    "transform_zyx",
    "register_volumes_3d",
    "save_transform_json",
    "load_transform_json",
    "sheet_identity_lock",
    "transfer_tifxyz_mesh",
]
__version__ = "0.3.0"
