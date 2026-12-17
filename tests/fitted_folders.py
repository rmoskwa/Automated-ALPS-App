"""
Header-only fitted-maps folders: small images of zeros named with the
pipeline's suffixes, for tests that look at names and headers, not values.
"""

import nibabel as nib
import numpy as np

LAB_SUFFIXES = ("FA", "tensor", "V1")
PAS_SUFFIXES = ("L2", "L3", "V2", "V3")
WARP = "jhu2subject_warp_coef"
DWI_NAMES = ("dwi_preproc.nii.gz", "bvecs_preproc", "bvals_preproc")
DWI_SUFFIXES = ("dwi_preproc", "bvecs_preproc", "bvals_preproc")
GRID = (4, 5, 6)
AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
# How many volumes each map holds; a suffix not listed is a single volume.
VOLUMES = {"tensor": 6, "V1": 3, "V2": 3, "V3": 3}


def save_map(path, grid=GRID, volumes=None, affine=AFFINE):
    """Write an image of zeros: 3D when ``volumes`` is None, else 4D."""
    shape = grid if volumes is None else (*grid, volumes)
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine), str(path))


def make_folder(
    tmp_path, suffixes=LAB_SUFFIXES + PAS_SUFFIXES, warp=True, prefix="scan7", dwi=DWI_NAMES
):
    """
    A fitted-maps folder named with the pipeline's suffixes: well-formed maps
    on one grid, and empty files for everything else.

    With a warp it holds no preprocessed DWI; without one it holds the ``dwi``
    names given.
    """
    folder = tmp_path / "fitted" / "sub-01"
    folder.mkdir(parents=True)
    for suffix in suffixes:
        save_map(folder / f"{prefix}_{suffix}.nii.gz", volumes=VOLUMES.get(suffix))
    for name in () if warp else dwi:
        (folder / f"{prefix}_{name}").write_bytes(b"")
    if warp:
        (folder / "registration").mkdir()
        (folder / "registration" / f"{prefix}_{WARP}.nii.gz").write_bytes(b"")
    return folder
