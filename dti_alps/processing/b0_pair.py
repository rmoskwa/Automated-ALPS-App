"""
Build the b=0 pair that ``dwifslpreproc -rpe_pair`` needs for topup.

``-rpe_pair`` wants one 4D SE-EPI series: the first half of its volumes in the
DWI's phase-encoding direction, the second half reversed. Many acquisitions --
a BIDS ``dir-PA`` b=0 scan among them -- supply only the reversed volume and
leave the matching one inside the DWI series itself. This module supplies the
missing half by pairing the DWI's first b=0 volume with that lone reversed
volume.

A leaf: numpy and nibabel only, no external tools.
"""

import nibabel as nib
import numpy as np

from .b0_extraction import parse_bvals


def is_single_volume(image_path: str) -> bool:
    """
    Whether ``image_path`` holds exactly one volume (3D, or 4D of length one).

    A single volume cannot be a pair, so it is the reversed half on its own.
    A series of two or more is assumed to be a complete pair already, and an
    image that cannot be read is reported as not single: either way the file
    goes to ``dwifslpreproc`` untouched, which then has the final say.
    """
    try:
        shape = nib.load(image_path).shape
    except Exception:
        return False
    return len(shape) == 3 or (len(shape) == 4 and shape[3] == 1)


def build_b0_pair(dwi_path: str, bvals_path: str, reverse_pe_path: str, output_path: str) -> None:
    """
    Write a two-volume series: the DWI's first b=0 volume, then the reversed one.

    Parameters
    ----------
    dwi_path : str
        The DWI series the pair is for; supplies the first volume.
    bvals_path : str
        b-values of ``dwi_path``, to locate its first b=0 volume.
    reverse_pe_path : str
        A single b=0 volume acquired with the opposite phase encoding.
    output_path : str
        Where to write the pair.

    Raises
    ------
    ValueError
        If the DWI has no b=0 volume, or the two images are not on the same
        voxel grid -- topup needs them to be.
    """
    b0_indices, _ = parse_bvals(bvals_path)
    if not b0_indices:
        raise ValueError(f"No b=0 volume in {dwi_path}; cannot pair it with {reverse_pe_path}")

    dwi_img = nib.load(dwi_path)
    reverse_img = nib.load(reverse_pe_path)

    forward = np.asarray(dwi_img.dataobj[..., b0_indices[0]], dtype=np.float32)
    reverse = np.asarray(reverse_img.dataobj, dtype=np.float32)
    if reverse.ndim == 4:
        reverse = reverse[..., 0]

    if forward.shape != reverse.shape:
        raise ValueError(
            "The reverse phase-encoding image is not on the diffusion data's voxel grid: "
            f"{reverse_pe_path} is {reverse.shape}, {dwi_path} is {forward.shape}"
        )

    header = dwi_img.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(None, None)
    pair = np.stack([forward, reverse], axis=3)
    nib.save(nib.Nifti1Image(pair, dwi_img.affine, header), output_path)
