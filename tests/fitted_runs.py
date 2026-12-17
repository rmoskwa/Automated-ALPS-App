"""
Fitted-maps folders with real values, and recording runners that stand in for
the registration toolchain by writing the files it would have written, so ROI
placement and ALPS calculation run for real on the result.
"""

import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np

from tests.fakes import FakeToolRunner

GRID = (20, 20, 12)
AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
SUBJECT = "sub-01"

# Where the stand-in applywarp puts each template, in voxels.
ROI_CENTRES = {
    "left_proj": (6, 10, 6),
    "left_assoc": (3, 10, 6),
    "right_proj": (13, 10, 6),
    "right_assoc": (16, 10, 6),
}

# The pipeline's tensor is in MRtrix component order, D11 D22 D33 D12 D13 D23.
# FSL writes Dxx Dxy Dxz Dyy Dyz Dzz: these MRtrix volumes, in this order.
FSL_ORDER = [0, 3, 4, 1, 5, 2]


class WarpingToolRunner(FakeToolRunner):
    """A recording runner whose ``applywarp`` writes the transformed template."""

    def run(self, cmd, *, on_line=None, cancel_check=None):
        result = super().run(cmd, on_line=on_line, cancel_check=cancel_check)
        if Path(cmd[0]).name == "applywarp":
            out = next(a.split("=", 1)[1] for a in cmd if a.startswith("--out="))
            centre = next(c for name, c in ROI_CENTRES.items() if f"_{name}_" in Path(out).name)
            data = np.zeros(GRID, dtype=np.float32)
            data[centre] = 1
            nib.save(nib.Nifti1Image(data, AFFINE), out)
        return result


class RegisteringToolRunner(WarpingToolRunner):
    """Also stands in for the registration tools: each writes the file it is asked for."""

    def run(self, cmd, *, on_line=None, cancel_check=None):
        result = super().run(cmd, on_line=on_line, cancel_check=cancel_check)
        tool = Path(cmd[0]).name
        if tool == "dwi2mask":
            save_image(cmd[2], np.ones(GRID))
        elif tool == "fslmaths":
            save_image(cmd[4], np.full(GRID, 0.5))
        elif tool == "flirt":
            Path(cmd[cmd.index("-omat") + 1]).write_text("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n")
        elif tool in ("fnirt", "invwarp"):
            flag = "--cout=" if tool == "fnirt" else "--out="
            save_image(next(a.split("=", 1)[1] for a in cmd if a.startswith(flag)), np.zeros(GRID))
        return result


def save_image(path, data):
    nib.save(nib.Nifti1Image(data.astype(np.float32), AFFINE), str(path))


def mrtrix_order_tensor(rng) -> np.ndarray:
    """Positive diagonal components, then smaller off-diagonal ones of either sign."""
    diagonal = rng.uniform(0.5e-3, 1.5e-3, (*GRID, 3))
    off_diagonal = rng.uniform(-2e-4, 2e-4, (*GRID, 3))
    return np.concatenate([diagonal, off_diagonal], axis=-1)


def make_fitted_folder(root, prefix="scan7", warp=True, subject=SUBJECT, seed=0) -> Path:
    """
    One subject's fitted maps under a prefix that is not the subject id.

    With ``warp`` the folder brings a registration; without, the preprocessed
    DWI and gradients a registration is computed from. ``seed`` draws the
    tensor and eigenvalue maps, so two subjects can hold different data.
    """
    folder = root / "fitted" / subject
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)

    save_image(folder / f"{prefix}_FA.nii.gz", np.full(GRID, 0.5))
    save_image(folder / f"{prefix}_tensor.nii.gz", mrtrix_order_tensor(rng))
    for name, axis in (("V1", 0), ("V2", 1), ("V3", 2)):
        vectors = np.zeros((*GRID, 3))
        vectors[..., axis] = 1
        save_image(folder / f"{prefix}_{name}.nii.gz", vectors)
    for name in ("L2", "L3"):
        save_image(folder / f"{prefix}_{name}.nii.gz", rng.uniform(0.3e-3, 0.6e-3, GRID))

    if warp:
        (folder / "registration").mkdir()
        save_image(
            folder / "registration" / f"{prefix}_jhu2subject_warp_coef.nii.gz", np.zeros(GRID)
        )
        save_image(folder / "registration" / f"{prefix}_brain_mask.nii.gz", np.ones(GRID))
    else:
        save_image(folder / f"{prefix}_dwi_preproc.nii.gz", np.ones((*GRID, 3)))
        (folder / f"{prefix}_bvecs_preproc").write_text("0 1 0\n0 0 1\n0 0 0\n")
        (folder / f"{prefix}_bvals_preproc").write_text("0 1000 1000\n")
    return folder


def snapshot(folder: Path) -> dict[str, str]:
    """Every file under ``folder``, by relative path, with a digest of its bytes."""
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }
