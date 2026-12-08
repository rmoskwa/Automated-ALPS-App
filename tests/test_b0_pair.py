"""
Tests for building the b=0 pair that ``dwifslpreproc -rpe_pair`` needs.

Real nibabel on tiny synthetic images: the module is a numpy/nibabel leaf, so
there is nothing to fake.
"""

import nibabel as nib
import numpy as np
import pytest

from dti_alps.processing.b0_pair import build_b0_pair, is_single_volume

SHAPE = (4, 5, 3)
AFFINE = np.diag([2.0, 2.0, 2.5, 1.0])


def _save(path, data) -> str:
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), AFFINE), str(path))
    return str(path)


def _dwi(tmp_path, bvals: str) -> tuple[str, str]:
    """A DWI whose volume ``i`` is filled with the value ``i + 1``."""
    n = len(bvals.split())
    data = np.stack([np.full(SHAPE, i + 1.0) for i in range(n)], axis=3)
    bval_path = tmp_path / "dwi.bval"
    bval_path.write_text(bvals + "\n")
    return _save(tmp_path / "dwi.nii.gz", data), str(bval_path)


class TestIsSingleVolume:
    def test_3d_image(self, tmp_path):
        assert is_single_volume(_save(tmp_path / "pa.nii.gz", np.zeros(SHAPE)))

    def test_4d_image_of_length_one(self, tmp_path):
        assert is_single_volume(_save(tmp_path / "pa.nii.gz", np.zeros((*SHAPE, 1))))

    def test_a_pair_is_not_single(self, tmp_path):
        assert not is_single_volume(_save(tmp_path / "pair.nii.gz", np.zeros((*SHAPE, 2))))

    def test_unreadable_image_is_not_single(self, tmp_path):
        # Left for dwifslpreproc to report, rather than failing here.
        assert not is_single_volume(str(tmp_path / "missing.nii.gz"))


class TestBuildB0Pair:
    def test_pairs_the_first_b0_with_the_reversed_volume(self, tmp_path):
        # The first b=0 is volume 1, not volume 0.
        dwi, bvals = _dwi(tmp_path, "1000 0 1000 0")
        reverse = _save(tmp_path / "pa.nii.gz", np.full(SHAPE, 99.0))
        out = str(tmp_path / "pair.nii.gz")

        build_b0_pair(dwi, bvals, reverse, out)

        pair = nib.load(out)
        data = pair.get_fdata()
        assert pair.shape == (*SHAPE, 2)
        assert np.all(data[..., 0] == 2.0)
        assert np.all(data[..., 1] == 99.0)
        assert np.allclose(pair.affine, AFFINE)

    def test_accepts_a_4d_single_volume(self, tmp_path):
        dwi, bvals = _dwi(tmp_path, "0 1000")
        reverse = _save(tmp_path / "pa.nii.gz", np.full((*SHAPE, 1), 7.0))
        out = str(tmp_path / "pair.nii.gz")

        build_b0_pair(dwi, bvals, reverse, out)

        assert nib.load(out).shape == (*SHAPE, 2)

    def test_scaled_integer_input_keeps_its_real_values(self, tmp_path):
        # Scanner NIfTIs are int16 with a slope/intercept; the pair must hold
        # the scaled values, not have the DWI's scaling re-applied to it.
        dwi, bvals = _dwi(tmp_path, "0 1000")
        img = nib.Nifti1Image(np.full(SHAPE, 10, dtype=np.int16), AFFINE)
        img.header.set_slope_inter(2.0, 5.0)
        reverse = str(tmp_path / "pa.nii.gz")
        nib.save(img, reverse)
        out = str(tmp_path / "pair.nii.gz")

        build_b0_pair(dwi, bvals, reverse, out)

        data = nib.load(out).get_fdata()
        assert np.all(data[..., 0] == 1.0)
        assert np.all(data[..., 1] == 25.0)

    def test_grid_mismatch_is_an_error(self, tmp_path):
        dwi, bvals = _dwi(tmp_path, "0 1000")
        reverse = _save(tmp_path / "pa.nii.gz", np.zeros((4, 5, 6)))

        with pytest.raises(ValueError, match="voxel grid"):
            build_b0_pair(dwi, bvals, reverse, str(tmp_path / "pair.nii.gz"))

    def test_dwi_without_b0_is_an_error(self, tmp_path):
        dwi, bvals = _dwi(tmp_path, "1000 1000")
        reverse = _save(tmp_path / "pa.nii.gz", np.zeros(SHAPE))

        with pytest.raises(ValueError, match="No b=0 volume"):
            build_b0_pair(dwi, bvals, reverse, str(tmp_path / "pair.nii.gz"))
