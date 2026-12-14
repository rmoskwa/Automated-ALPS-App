"""
Tests for fitted-maps folder inspection (``processing/fitted_maps.py``).

Inspection only looks at names, so the folders here hold empty files. The import
and the run built on it are driven from the batch route in
``tests/test_roi_only_run.py``.
"""

import pytest

from dti_alps.processing.fitted_maps import (
    AMBIGUOUS,
    FOUND,
    MISSING,
    FittedMapsError,
    check_fitted_run,
    inspect_fitted_maps,
)
from dti_alps.processing.state import BatchConfig

LAB_SUFFIXES = ("FA", "tensor", "V1")
PAS_SUFFIXES = ("L2", "L3", "V2", "V3")
WARP = "jhu2subject_warp_coef"
DWI_NAMES = ("dwi_preproc.nii.gz", "bvecs_preproc", "bvals_preproc")
DWI_SUFFIXES = ("dwi_preproc", "bvecs_preproc", "bvals_preproc")


def make_folder(
    tmp_path, suffixes=LAB_SUFFIXES + PAS_SUFFIXES, warp=True, prefix="scan7", dwi=DWI_NAMES
):
    """
    A fitted-maps folder of empty files named with the pipeline's suffixes.

    With a warp it holds no preprocessed DWI; without one it holds the ``dwi``
    names given.
    """
    folder = tmp_path / "fitted" / "sub-01"
    folder.mkdir(parents=True)
    for suffix in suffixes:
        (folder / f"{prefix}_{suffix}.nii.gz").write_bytes(b"")
    for name in () if warp else dwi:
        (folder / f"{prefix}_{name}").write_bytes(b"")
    if warp:
        (folder / "registration").mkdir()
        (folder / "registration" / f"{prefix}_{WARP}.nii.gz").write_bytes(b"")
    return folder


def statuses(inspection):
    return {f.suffix: f.status for f in inspection.files}


class TestInspection:
    def test_a_complete_folder(self, tmp_path):
        folder = make_folder(tmp_path)

        inspection = inspect_fitted_maps(str(folder), "Both")

        assert statuses(inspection) == dict.fromkeys(LAB_SUFFIXES + PAS_SUFFIXES, FOUND)
        assert inspection.reuses_warp is True
        assert inspection.ok is True

    def test_found_files_carry_their_path(self, tmp_path):
        folder = make_folder(tmp_path)

        fa = inspect_fitted_maps(str(folder), "ALPS-LAB").files[0]

        assert (fa.suffix, fa.path) == ("FA", str(folder / "scan7_FA.nii.gz"))

    @pytest.mark.parametrize("absent", LAB_SUFFIXES)
    def test_each_missing_file_is_reported(self, tmp_path, absent):
        folder = make_folder(tmp_path, suffixes=[s for s in LAB_SUFFIXES if s != absent])

        inspection = inspect_fitted_maps(str(folder), "ALPS-LAB")

        assert statuses(inspection)[absent] == MISSING
        assert inspection.ok is False

    def test_alps_lab_does_not_require_the_pas_maps(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)

        inspection = inspect_fitted_maps(str(folder), "ALPS-LAB")

        assert set(statuses(inspection)) == set(LAB_SUFFIXES)
        assert inspection.ok is True

    @pytest.mark.parametrize("method", ["ALPS-PAS", "Both"])
    @pytest.mark.parametrize("absent", PAS_SUFFIXES)
    def test_pas_methods_require_the_pas_maps(self, tmp_path, method, absent):
        folder = make_folder(
            tmp_path, suffixes=[s for s in LAB_SUFFIXES + PAS_SUFFIXES if s != absent]
        )

        inspection = inspect_fitted_maps(str(folder), method)

        assert statuses(inspection)[absent] == MISSING
        assert inspection.ok is False

    def test_a_suffix_matching_two_files_is_ambiguous(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        (folder / "other_FA.nii.gz").write_bytes(b"")

        inspection = inspect_fitted_maps(str(folder), "ALPS-LAB")

        fa = inspection.files[0]
        assert fa.status == AMBIGUOUS
        assert fa.path is None
        assert sorted(fa.matches) == [
            str(folder / "other_FA.nii.gz"),
            str(folder / "scan7_FA.nii.gz"),
        ]
        assert inspection.ok is False

    def test_with_a_warp_the_dwi_and_gradients_are_not_required(self, tmp_path):
        folder = make_folder(tmp_path)

        inspection = inspect_fitted_maps(str(folder), "Both")

        assert inspection.registration_inputs == ()
        assert inspection.ok is True

    def test_without_a_warp_the_dwi_and_gradients_are_required(self, tmp_path):
        folder = make_folder(tmp_path, warp=False)

        inspection = inspect_fitted_maps(str(folder), "Both")

        assert inspection.warp.status == MISSING
        assert inspection.reuses_warp is False
        assert {f.suffix: f.status for f in inspection.registration_inputs} == dict.fromkeys(
            DWI_SUFFIXES, FOUND
        )
        assert inspection.registration_inputs[0].path == str(folder / "scan7_dwi_preproc.nii.gz")
        assert inspection.ok is True

    @pytest.mark.parametrize("absent", range(3))
    def test_without_a_warp_each_absent_registration_input_is_missing(self, tmp_path, absent):
        present = tuple(n for i, n in enumerate(DWI_NAMES) if i != absent)
        folder = make_folder(tmp_path, warp=False, dwi=present)

        inspection = inspect_fitted_maps(str(folder), "Both")

        assert inspection.registration_inputs[absent].status == MISSING
        assert inspection.ok is False

    def test_without_a_warp_two_dwi_series_are_ambiguous(self, tmp_path):
        folder = make_folder(tmp_path, warp=False)
        (folder / "other_dwi_preproc.nii.gz").write_bytes(b"")

        inspection = inspect_fitted_maps(str(folder), "Both")

        assert inspection.registration_inputs[0].status == AMBIGUOUS
        assert inspection.ok is False

    def test_two_warps_are_ambiguous(self, tmp_path):
        folder = make_folder(tmp_path)
        (folder / "registration" / f"old_{WARP}.nii.gz").write_bytes(b"")

        inspection = inspect_fitted_maps(str(folder), "Both")

        assert inspection.warp.status == AMBIGUOUS
        assert inspection.reuses_warp is False
        assert inspection.ok is False

    def test_the_brain_mask_is_optional(self, tmp_path):
        folder = make_folder(tmp_path)
        assert inspect_fitted_maps(str(folder), "Both").brain_mask_path is None

        mask = folder / "registration" / "scan7_brain_mask.nii.gz"
        mask.write_bytes(b"")
        assert inspect_fitted_maps(str(folder), "Both").brain_mask_path == str(mask)

    def test_a_folder_that_does_not_exist_reports_everything_missing(self, tmp_path):
        inspection = inspect_fitted_maps(str(tmp_path / "nowhere"), "ALPS-LAB")

        assert statuses(inspection) == dict.fromkeys(LAB_SUFFIXES, MISSING)


class TestCheckFittedRun:
    """The refusal both front ends reach before anything is written."""

    def _config(self, folder, output, **overrides):
        return BatchConfig(
            start_from="fitted", fitted_dir=str(folder), output_dir=str(output), **overrides
        )

    def test_a_complete_folder_passes(self, tmp_path):
        folder = make_folder(tmp_path)

        inspection = check_fitted_run(self._config(folder, tmp_path / "out"), "sub-01")

        assert inspection.reuses_warp is True

    def test_a_missing_file_is_named(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=("FA", "V1"))

        with pytest.raises(FittedMapsError, match=r"\*_tensor\.nii\.gz"):
            check_fitted_run(
                self._config(folder, tmp_path / "out", alps_method="ALPS-LAB"), "sub-01"
            )

    def test_an_ambiguous_file_names_its_matches(self, tmp_path):
        folder = make_folder(tmp_path)
        (folder / "other_V1.nii.gz").write_bytes(b"")

        with pytest.raises(FittedMapsError, match=r"other_V1\.nii\.gz"):
            check_fitted_run(self._config(folder, tmp_path / "out"), "sub-01")

    def test_a_folder_without_a_warp_passes_when_it_holds_the_dwi(self, tmp_path):
        folder = make_folder(tmp_path, warp=False)

        inspection = check_fitted_run(self._config(folder, tmp_path / "out"), "sub-01")

        assert inspection.reuses_warp is False

    def test_neither_a_warp_nor_the_dwi_names_every_missing_file(self, tmp_path):
        folder = make_folder(tmp_path, warp=False, dwi=())

        with pytest.raises(FittedMapsError) as refusal:
            check_fitted_run(self._config(folder, tmp_path / "out"), "sub-01")

        message = str(refusal.value)
        for pattern in ("*_dwi_preproc.nii.gz", "*_bvecs_preproc", "*_bvals_preproc"):
            assert f"missing: {pattern}" in message
        assert "jhu2subject_warp_coef" in message

    def test_two_warps_are_refused_whatever_else_the_folder_holds(self, tmp_path):
        folder = make_folder(tmp_path)
        (folder / "registration" / f"old_{WARP}.nii.gz").write_bytes(b"")

        with pytest.raises(FittedMapsError, match="ambiguous"):
            check_fitted_run(self._config(folder, tmp_path / "out"), "sub-01")

    @pytest.mark.parametrize("where", ["folder", "parent", "inside"])
    def test_output_must_not_be_the_source(self, tmp_path, where):
        folder = make_folder(tmp_path)
        output = {"folder": folder, "parent": folder.parent, "inside": folder / "results"}[where]

        with pytest.raises(FittedMapsError, match="output directory"):
            check_fitted_run(self._config(folder, output), "sub-01")

    def test_no_folder_given(self, tmp_path):
        config = BatchConfig(start_from="fitted", output_dir=str(tmp_path / "out"))

        with pytest.raises(FittedMapsError, match="fitted-maps folder"):
            check_fitted_run(config, "sub-01")

    def test_a_subject_folder_linked_to_the_source_is_refused(self, tmp_path):
        folder = make_folder(tmp_path)
        output = tmp_path / "out"
        output.mkdir()
        (output / "sub-01").symlink_to(folder, target_is_directory=True)

        with pytest.raises(FittedMapsError, match="output directory"):
            check_fitted_run(self._config(folder, output), "sub-01")
