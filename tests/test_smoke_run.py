"""
The smoke run: a run from raw DWI with the real tools, checked for sane outputs.

The reference subject is sub-01, ses-01 of OpenNeuro ds008695, made small
(``tests/reference_data/derive_ds008695.py``): the whole brain at 3 mm, three
b=0 volumes and sixteen of the b=900 shell, with its reverse-PE b=0. The run
goes through the CLI's ``run`` verb in-process, with the reverse-PE pair scheme,
ROI method Both and ALPS method Both, and executes every stage, registration
against the JHU FA template included. It answers one question: do the stages
still run end to end?

Only invariants are asserted. ``eddy`` is not reproducible across machines, and
at 3 mm the default sphere is a single voxel, so the values mean nothing.

Opt-in, because it needs MRtrix3 and FSL and fetches the reference data. It
takes minutes::

    pytest -m integration tests/test_smoke_run.py
"""

import math
import tarfile
from collections.abc import Iterator
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage

from dti_alps.cli.main import EXIT_OK, main
from dti_alps.processing import results_layout
from tests import golden_run
from tests.reference_data import DS008695_SMOKE_SUBJECT, fetch

pytestmark = pytest.mark.integration

# The reference subject's id: the name of its folder.
SUBJECT = "sub-01"
VOLUMES = 19

# The thread count of `topup` and `eddy`: a hosted runner's cores, fixed so that
# a run does not depend on the machine.
THREADS = 4

# Speed over accuracy, through per-stage options; the application's defaults
# are untouched. `eddy` is seeded, told not to check that sixteen directions
# make a shell, and given its threads, as `topup` is. `fnirt` works on coarser
# grids, for fewer iterations, than a real run; it needs its four levels kept.
#
# No `--nthreads`: where MRtrix3 and FSL share one `bin`, as in the pinned
# environment, `dwifslpreproc -nthreads` passes the flag on to `topup`, which
# refuses it.
PROTOCOL = (
    "--rpe-scheme", "pair",
    "--roi-method", "Both",
    "--method", "Both",
    "--opt", f"dwifslpreproc:-topup_options=--nthr={THREADS}",
    "--opt", f"dwifslpreproc:-eddy_options=--data_is_shelled --initrand=1 --nthr={THREADS}",
    "--opt", "fnirt:--subsamp=8,8,4,4",
    "--opt", "fnirt:--miter=3,3,2,2",
    "--opt", "fnirt:--warpres=20,20,20",
)  # fmt: skip

ROI_DIRS = ("rois", "rois_adaptive")
RESULTS = ("alps_results.csv", "alps_results_rois_adaptive.csv")


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    """The output directory of the smoke run, over a fresh copy of the reference subject."""
    root = tmp_path_factory.mktemp("smoke_run")
    with tarfile.open(fetch(DS008695_SMOKE_SUBJECT)) as archive:
        archive.extractall(root / "raw", filter="data")
    out = root / "out"

    code = main(["run", "--subjects", str(root / "raw" / SUBJECT), "--output", str(out), *PROTOCOL])
    assert code == EXIT_OK
    return out


def image(output: Path, name: str) -> nib.Nifti1Image:
    """A subject-level output image, e.g. ``FA`` or ``registration/..._brain_mask``."""
    return nib.load(output / SUBJECT / name)


def fitted(output: Path, suffix: str) -> nib.Nifti1Image:
    return image(output, f"{SUBJECT}_{suffix}.nii.gz")


def brain_mask(output: Path) -> nib.Nifti1Image:
    name = results_layout.brain_mask_name(SUBJECT)
    return image(output, f"{results_layout.REGISTRATION_DIR}/{name}")


def roi_masks(output: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Every placed ROI as ``(label, boolean array)``."""
    for roi_dir in ROI_DIRS:
        for roi_name in results_layout.ROI_NAMES:
            mask = image(output, f"{roi_dir}/{results_layout.roi_mask_name(SUBJECT, roi_name)}")
            yield f"{roi_dir}/{roi_name}", np.asanyarray(mask.dataobj) > 0


def test_every_stage_leaves_its_outputs_on_one_grid(output):
    preprocessed = fitted(output, "dwi_preproc")
    grid = preprocessed.shape[:3]

    assert preprocessed.shape == (*grid, VOLUMES)
    assert fitted(output, "tensor").shape == (*grid, 6)
    assert fitted(output, "FA").shape == grid
    for vector in ("V1", "V2", "V3"):
        assert fitted(output, vector).shape == (*grid, 3)
    for value in ("L2", "L3"):
        assert fitted(output, value).shape == grid
    assert brain_mask(output).shape == grid
    registration = output / SUBJECT / results_layout.REGISTRATION_DIR
    assert (registration / results_layout.inverse_warp_name(SUBJECT)).is_file()
    for label, mask in roi_masks(output):
        assert mask.shape == grid, label
    for name in RESULTS:
        assert (output / name).is_file()


def test_rotated_gradient_directions_are_unit_length(output):
    bvecs = np.loadtxt(output / SUBJECT / f"{SUBJECT}_bvecs_preproc")
    bvals = np.loadtxt(output / SUBJECT / f"{SUBJECT}_bvals_preproc")

    assert bvecs.shape == (3, VOLUMES)
    assert bvals.shape == (VOLUMES,)
    weighted = bvals > 0
    assert weighted.sum() == 16
    assert np.allclose(np.linalg.norm(bvecs[:, weighted], axis=0), 1, atol=1e-3)


def test_fa_lies_between_zero_and_one_inside_the_brain(output):
    # Off the brain's surface: a noisy voxel on it can fit a tensor with a
    # negative eigenvalue, whose FA exceeds one without any stage having failed.
    fa = fitted(output, "FA").get_fdata()
    interior = ndimage.binary_erosion(brain_mask(output).get_fdata() > 0)

    assert interior.any()
    assert np.isfinite(fa[interior]).all()
    assert fa[interior].min() >= 0
    assert fa[interior].max() <= 1


def test_every_roi_lies_inside_the_brain_mask(output):
    brain = brain_mask(output).get_fdata() > 0

    for label, mask in roi_masks(output):
        assert mask.any(), f"{label} is empty"
        assert brain[mask].all(), f"{label} leaves the brain mask"


def test_alps_values_are_finite_and_positive(output):
    alps = golden_run.read_outcome(output, SUBJECT)["alps"]

    assert sorted(alps) == sorted(RESULTS)
    for name in RESULTS:
        values = alps[name][SUBJECT]
        assert len(values) == 6, name
        for column, value in values.items():
            assert value is not None, f"{name}: {column} is empty"
            assert math.isfinite(value) and value > 0, f"{name}: {column} = {value}"
