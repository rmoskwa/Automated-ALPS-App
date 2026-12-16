"""
Tests for fitted-input discovery, inspection and refusal (``processing/fitted_maps.py``).

Discovery looks at names and inspection at headers, so the maps here are small images of
zeros and every other file is empty. The import and the run built on it are
driven from the batch route in ``tests/test_roi_only_run.py``.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from dti_alps.processing.discovery import SubjectFiles
from dti_alps.processing.fitted_maps import (
    AMBIGUOUS,
    DEFAULT_PATTERNS,
    FOUND,
    MISSING,
    ROLES,
    FittedMapsError,
    check_fitted_run,
    discover_fitted_inputs,
    expand_fitted_folders,
    inspect_fitted_inputs,
    output_enters_fitted_inputs,
    run_roles,
)
from dti_alps.processing.state import BatchConfig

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


def statuses(discovery):
    return {f.role: f.status for f in discovery.maps}


class TestDiscovery:
    def test_the_roles_are_fixed_and_ordered(self):
        assert ROLES == (
            "FA",
            "tensor",
            "V1",
            "L2",
            "L3",
            "V2",
            "V3",
            "warp",
            "brain_mask",
            "dwi_preproc",
            "bvecs_preproc",
            "bvals_preproc",
        )

    def test_the_default_patterns_are_the_pipelines_own_names(self):
        assert DEFAULT_PATTERNS == {
            "FA": "*_FA.nii.gz",
            "tensor": "*_tensor.nii.gz",
            "V1": "*_V1.nii.gz",
            "L2": "*_L2.nii.gz",
            "L3": "*_L3.nii.gz",
            "V2": "*_V2.nii.gz",
            "V3": "*_V3.nii.gz",
            "warp": "registration/*_jhu2subject_warp_coef.nii.gz",
            "brain_mask": "registration/*_brain_mask.nii.gz",
            "dwi_preproc": "*_dwi_preproc.nii.gz",
            "bvecs_preproc": "*_bvecs_preproc",
            "bvals_preproc": "*_bvals_preproc",
        }

    def test_a_complete_folder(self, tmp_path):
        folder = make_folder(tmp_path)

        discovery = discover_fitted_inputs(str(folder), "Both")

        assert statuses(discovery) == dict.fromkeys(LAB_SUFFIXES + PAS_SUFFIXES, FOUND)
        assert discovery.reuses_warp is True
        assert discovery.complete is True

    def test_found_files_carry_their_path(self, tmp_path):
        folder = make_folder(tmp_path)

        fa = discover_fitted_inputs(str(folder), "ALPS-LAB")["FA"]

        assert (fa.role, fa.path) == ("FA", str(folder / "scan7_FA.nii.gz"))

    def test_paths_maps_each_found_role_to_its_file(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)

        paths = discover_fitted_inputs(str(folder), "ALPS-LAB").paths

        assert paths == {
            "FA": str(folder / "scan7_FA.nii.gz"),
            "tensor": str(folder / "scan7_tensor.nii.gz"),
            "V1": str(folder / "scan7_V1.nii.gz"),
            "warp": str(folder / "registration" / f"scan7_{WARP}.nii.gz"),
        }

    @pytest.mark.parametrize("absent", LAB_SUFFIXES)
    def test_each_missing_file_is_reported(self, tmp_path, absent):
        folder = make_folder(tmp_path, suffixes=[s for s in LAB_SUFFIXES if s != absent])

        discovery = discover_fitted_inputs(str(folder), "ALPS-LAB")

        assert statuses(discovery)[absent] == MISSING
        assert absent not in discovery.paths
        assert discovery.complete is False

    def test_alps_lab_does_not_look_for_the_pas_maps(self, tmp_path):
        folder = make_folder(tmp_path)

        discovery = discover_fitted_inputs(str(folder), "ALPS-LAB")

        assert set(statuses(discovery)) == set(LAB_SUFFIXES)
        assert not set(PAS_SUFFIXES) & set(discovery.paths)

    @pytest.mark.parametrize("method", ["ALPS-PAS", "Both"])
    @pytest.mark.parametrize("absent", PAS_SUFFIXES)
    def test_pas_methods_require_the_pas_maps(self, tmp_path, method, absent):
        folder = make_folder(
            tmp_path, suffixes=[s for s in LAB_SUFFIXES + PAS_SUFFIXES if s != absent]
        )

        discovery = discover_fitted_inputs(str(folder), method)

        assert statuses(discovery)[absent] == MISSING
        assert discovery.complete is False

    def test_a_pattern_matching_two_files_is_ambiguous(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        (folder / "other_FA.nii.gz").write_bytes(b"")

        discovery = discover_fitted_inputs(str(folder), "ALPS-LAB")

        fa = discovery["FA"]
        assert fa.status == AMBIGUOUS
        assert fa.path is None
        assert sorted(fa.matches) == [
            str(folder / "other_FA.nii.gz"),
            str(folder / "scan7_FA.nii.gz"),
        ]
        assert "FA" not in discovery.paths
        assert discovery.complete is False

    def test_a_custom_pattern_finds_a_file_named_another_way(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=("tensor", "V1"))
        save_map(folder / "scan7_fractional.nii.gz")

        discovery = discover_fitted_inputs(str(folder), "ALPS-LAB", {"FA": "*_fractional.nii.gz"})

        assert discovery["FA"].path == str(folder / "scan7_fractional.nii.gz")
        assert discovery["FA"].pattern == "*_fractional.nii.gz"
        assert discovery["tensor"].status == FOUND  # the other roles keep their defaults
        assert discovery.complete is True

    def test_a_prefix_style_pattern(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=("tensor", "V1"))
        save_map(folder / "dti_FA.nii")

        discovery = discover_fitted_inputs(str(folder), "ALPS-LAB", {"FA": "dti_FA*"})

        assert discovery["FA"].path == str(folder / "dti_FA.nii")

    def test_the_default_warp_pattern_looks_in_the_registration_subfolder(self, tmp_path):
        folder = make_folder(tmp_path)
        (folder / f"beside_{WARP}.nii.gz").write_bytes(b"")

        warp = discover_fitted_inputs(str(folder), "Both")["warp"]

        assert warp.path == str(folder / "registration" / f"scan7_{WARP}.nii.gz")

    def test_a_warp_pattern_without_the_prefix_looks_in_the_folder_itself(self, tmp_path):
        folder = make_folder(tmp_path, warp=False)
        (folder / f"beside_{WARP}.nii.gz").write_bytes(b"")

        warp = discover_fitted_inputs(str(folder), "Both", {"warp": f"*_{WARP}.nii.gz"})["warp"]

        assert warp.path == str(folder / f"beside_{WARP}.nii.gz")

    def test_glob_characters_in_the_folder_name_are_literal(self, tmp_path):
        folder = make_folder(tmp_path / "study [v2]*")
        make_folder(tmp_path / "study v")  # what "[v2]*" would match as a glob

        discovery = discover_fitted_inputs(str(folder), "Both")

        assert discovery.complete is True
        assert discovery["FA"].path == str(folder / "scan7_FA.nii.gz")

    def test_with_a_warp_the_dwi_and_gradients_are_not_required(self, tmp_path):
        folder = make_folder(tmp_path)

        discovery = discover_fitted_inputs(str(folder), "Both")

        assert discovery.registration_inputs == ()
        assert discovery.complete is True

    def test_without_a_warp_the_dwi_and_gradients_are_required(self, tmp_path):
        folder = make_folder(tmp_path, warp=False)

        discovery = discover_fitted_inputs(str(folder), "Both")

        assert discovery.warp.status == MISSING
        assert discovery.reuses_warp is False
        assert {f.role: f.status for f in discovery.registration_inputs} == dict.fromkeys(
            DWI_SUFFIXES, FOUND
        )
        assert discovery.registration_inputs[0].path == str(folder / "scan7_dwi_preproc.nii.gz")
        assert discovery.complete is True

    @pytest.mark.parametrize("absent", range(3))
    def test_without_a_warp_each_absent_registration_input_is_missing(self, tmp_path, absent):
        present = tuple(n for i, n in enumerate(DWI_NAMES) if i != absent)
        folder = make_folder(tmp_path, warp=False, dwi=present)

        discovery = discover_fitted_inputs(str(folder), "Both")

        assert discovery.registration_inputs[absent].status == MISSING
        assert discovery.complete is False

    def test_without_a_warp_two_dwi_series_are_ambiguous(self, tmp_path):
        folder = make_folder(tmp_path, warp=False)
        (folder / "other_dwi_preproc.nii.gz").write_bytes(b"")

        discovery = discover_fitted_inputs(str(folder), "Both")

        assert discovery.registration_inputs[0].status == AMBIGUOUS
        assert discovery.complete is False

    def test_two_warps_are_ambiguous(self, tmp_path):
        folder = make_folder(tmp_path)
        (folder / "registration" / f"old_{WARP}.nii.gz").write_bytes(b"")

        discovery = discover_fitted_inputs(str(folder), "Both")

        assert discovery.warp.status == AMBIGUOUS
        assert discovery.reuses_warp is False
        assert discovery.complete is False

    def test_the_brain_mask_is_optional(self, tmp_path):
        folder = make_folder(tmp_path)
        assert discover_fitted_inputs(str(folder), "Both").brain_mask.path is None
        assert discover_fitted_inputs(str(folder), "Both").complete is True

        mask = folder / "registration" / "scan7_brain_mask.nii.gz"
        mask.write_bytes(b"")
        assert discover_fitted_inputs(str(folder), "Both").brain_mask.path == str(mask)

    def test_a_folder_that_does_not_exist_reports_everything_missing(self, tmp_path):
        discovery = discover_fitted_inputs(str(tmp_path / "nowhere"), "ALPS-LAB")

        assert statuses(discovery) == dict.fromkeys(LAB_SUFFIXES, MISSING)
        assert discovery.paths == {}

    def test_it_reads_names_only(self, tmp_path):
        """Every file here is empty: not an image, and still found."""
        folder = tmp_path / "fitted"
        folder.mkdir()
        for suffix in LAB_SUFFIXES:
            (folder / f"x_{suffix}.nii.gz").write_bytes(b"")

        assert statuses(discover_fitted_inputs(str(folder), "ALPS-LAB")) == dict.fromkeys(
            LAB_SUFFIXES, FOUND
        )


def scattered_inputs(tmp_path, warp=True, method_roles=LAB_SUFFIXES + PAS_SUFFIXES):
    """
    Fitted inputs spread over three directories and named another way than the
    pipeline's: FA and the eigen maps in ``maps/``, the tensor in
    ``elsewhere/tensors/``, and registration's files in ``reg/``.
    """
    maps, tensors, reg = tmp_path / "maps", tmp_path / "elsewhere" / "tensors", tmp_path / "reg"
    for folder in (maps, tensors, reg):
        folder.mkdir(parents=True)
    inputs = {}
    for role in method_roles:
        path = (tensors / "dt.nii.gz") if role == "tensor" else (maps / f"dti_{role}.nii.gz")
        save_map(path, volumes=VOLUMES.get(role))
        inputs[role] = str(path)
    names = (
        {"warp": "w.nii.gz"} if warp else dict(zip(DWI_SUFFIXES, ("d.nii.gz", "d.bvec", "d.bval")))
    )
    for role, name in names.items():
        (reg / name).write_bytes(b"")
        inputs[role] = str(reg / name)
    return inputs


class TestRunRoles:
    """run_roles(): which roles a run reads (PRD 0030 decision 3)."""

    def test_with_warp_reuse_the_warp_and_brain_mask_are_read_and_the_dwi_is_not(self):
        assert run_roles("ALPS-LAB", reuses_warp=True) == (
            "FA",
            "tensor",
            "V1",
            "warp",
            "brain_mask",
        )

    def test_without_warp_reuse_the_preprocessed_dwi_is_read_and_no_warp_or_mask(self):
        assert run_roles("ALPS-LAB", reuses_warp=False) == (
            "FA",
            "tensor",
            "V1",
            "dwi_preproc",
            "bvecs_preproc",
            "bvals_preproc",
        )

    @pytest.mark.parametrize("method", ["ALPS-PAS", "Both"])
    def test_the_pas_maps_are_read_only_when_the_method_computes_alps_pas(self, method):
        assert run_roles(method, reuses_warp=True)[:7] == (
            "FA",
            "tensor",
            "V1",
            "L2",
            "L3",
            "V2",
            "V3",
        )


class TestInspection:
    """Inspection works from the role -> path mapping alone."""

    def test_complete_inputs_with_a_warp(self, tmp_path):
        inputs = scattered_inputs(tmp_path)

        inspection = inspect_fitted_inputs(inputs, "Both")

        assert inspection.ok is True
        assert inspection.missing == ()
        assert inspection.reuses_warp is True
        assert inspection.brain_mask_source is None
        assert inspection.inputs == inputs

    def test_it_never_looks_beside_the_paths_it_is_given(self, tmp_path):
        """A folder that discovery would call ambiguous is fine once one file is chosen."""
        inputs = scattered_inputs(tmp_path)
        save_map(tmp_path / "maps" / "other_FA.nii.gz")

        assert inspect_fitted_inputs(inputs, "Both").ok is True

    @pytest.mark.parametrize("absent", LAB_SUFFIXES)
    def test_each_required_map_without_a_path_is_missing(self, tmp_path, absent):
        inputs = scattered_inputs(tmp_path)
        del inputs[absent]

        inspection = inspect_fitted_inputs(inputs, "ALPS-LAB")

        assert inspection.missing == (absent,)
        assert inspection.ok is False

    def test_an_empty_path_is_missing(self, tmp_path):
        inputs = scattered_inputs(tmp_path) | {"FA": ""}

        assert inspect_fitted_inputs(inputs, "ALPS-LAB").missing == ("FA",)

    def test_alps_lab_does_not_require_or_read_the_pas_maps(self, tmp_path):
        inputs = scattered_inputs(tmp_path)
        save_map(inputs["V2"], grid=(9, 9, 9), volumes=1)

        inspection = inspect_fitted_inputs(inputs, "ALPS-LAB")

        assert inspection.ok is True
        assert not set(PAS_SUFFIXES) & set(inspection.inputs)

    @pytest.mark.parametrize("method", ["ALPS-PAS", "Both"])
    def test_pas_methods_require_the_pas_maps(self, tmp_path, method):
        inputs = scattered_inputs(tmp_path, method_roles=LAB_SUFFIXES)

        assert inspect_fitted_inputs(inputs, method).missing == PAS_SUFFIXES

    def test_with_a_warp_the_dwi_and_gradients_are_not_required(self, tmp_path):
        inputs = scattered_inputs(tmp_path)

        inspection = inspect_fitted_inputs(inputs, "Both")

        assert not set(DWI_SUFFIXES) & set(inspection.missing)

    def test_without_a_warp_the_dwi_and_gradients_are_required(self, tmp_path):
        inputs = scattered_inputs(tmp_path, warp=False)

        inspection = inspect_fitted_inputs(inputs, "Both")

        assert inspection.reuses_warp is False
        assert inspection.ok is True
        source = inspection.brain_mask_source
        assert (source.dwi, source.bvecs, source.bvals) == tuple(inputs[r] for r in DWI_SUFFIXES)

    @pytest.mark.parametrize("absent", DWI_SUFFIXES)
    def test_without_a_warp_each_absent_registration_input_is_missing(self, tmp_path, absent):
        inputs = scattered_inputs(tmp_path, warp=False)
        del inputs[absent]

        inspection = inspect_fitted_inputs(inputs, "Both")

        assert inspection.missing == (absent,)
        assert inspection.brain_mask_source is None
        assert inspection.ok is False

    def test_the_brain_mask_is_optional(self, tmp_path):
        inputs = scattered_inputs(tmp_path)
        assert inspect_fitted_inputs(inputs, "Both").brain_mask_path is None

        mask = tmp_path / "reg" / "mask.nii.gz"
        mask.write_bytes(b"")
        inspection = inspect_fitted_inputs(inputs | {"brain_mask": str(mask)}, "Both")

        assert inspection.brain_mask_path == str(mask)
        assert inspection.ok is True

    def test_a_brain_mask_without_a_warp_is_not_read(self, tmp_path):
        inputs = scattered_inputs(tmp_path, warp=False)
        inputs["brain_mask"] = str(tmp_path / "reg" / "mask.nii.gz")

        inspection = inspect_fitted_inputs(inputs, "Both")

        assert inspection.brain_mask_path is None
        assert inspection.ok is True

    def test_a_warp_path_that_is_not_a_file_is_named(self, tmp_path):
        inputs = scattered_inputs(tmp_path)
        (tmp_path / "reg" / "w.nii.gz").unlink()

        inspection = inspect_fitted_inputs(inputs, "Both")

        (problem,) = inspection.header_problems
        assert problem.path == inputs["warp"]
        assert inspection.ok is False

    def test_no_inputs_at_all(self):
        inspection = inspect_fitted_inputs({}, "ALPS-LAB")

        assert inspection.missing == (*LAB_SUFFIXES, *DWI_SUFFIXES)
        assert inspection.ok is False


class TestHeaderChecks:
    def test_well_formed_inputs_have_no_header_problems(self, tmp_path):
        inputs = scattered_inputs(tmp_path)

        assert inspect_fitted_inputs(inputs, "Both").header_problems == ()

    def test_a_map_on_another_grid_is_named(self, tmp_path):
        inputs = scattered_inputs(tmp_path)
        save_map(inputs["V1"], grid=(4, 5, 7), volumes=3)

        inspection = inspect_fitted_inputs(inputs, "ALPS-LAB")

        (problem,) = inspection.header_problems
        assert problem.path == inputs["V1"]
        assert "grid" in problem.message
        assert inspection.ok is False

    def test_a_map_with_the_same_dimensions_elsewhere_in_space_is_named(self, tmp_path):
        inputs = scattered_inputs(tmp_path)
        save_map(inputs["V1"], volumes=3, affine=np.diag([1.0, 1.0, 1.0, 1.0]))

        (problem,) = inspect_fitted_inputs(inputs, "ALPS-LAB").header_problems

        assert problem.path == inputs["V1"]
        assert "grid" in problem.message

    @pytest.mark.parametrize("volumes", [None, 3, 9])
    def test_a_tensor_without_six_volumes_is_named(self, tmp_path, volumes):
        inputs = scattered_inputs(tmp_path)
        save_map(inputs["tensor"], volumes=volumes)

        inspection = inspect_fitted_inputs(inputs, "ALPS-LAB")

        (problem,) = inspection.header_problems
        assert problem.path == inputs["tensor"]
        assert "6 volumes" in problem.message
        assert inspection.ok is False

    @pytest.mark.parametrize("role", ["V1", "V2", "V3"])
    def test_an_eigenvector_map_without_three_volumes_is_named(self, tmp_path, role):
        inputs = scattered_inputs(tmp_path)
        save_map(inputs[role], volumes=6)

        inspection = inspect_fitted_inputs(inputs, "Both")

        (problem,) = inspection.header_problems
        assert problem.path == inputs[role]
        assert "3 volumes" in problem.message
        assert inspection.ok is False

    def test_a_map_that_is_not_an_image_is_named(self, tmp_path):
        inputs = scattered_inputs(tmp_path)
        open(inputs["FA"], "wb").close()

        (problem,) = inspect_fitted_inputs(inputs, "ALPS-LAB").header_problems

        assert problem.path == inputs["FA"]


def _subject(inputs) -> SubjectFiles:
    """The subject ``sub-01``, carrying ``inputs`` as its fitted inputs."""
    return SubjectFiles(folder_path="", subject_id="sub-01", fitted_inputs=dict(inputs))


class TestCheckFittedRun:
    """The refusal both front ends reach before anything is written."""

    def _run(self, folder, output, **overrides):
        """A run from ``folder`` the way a front end starts one: config, subject, discovery."""
        config = BatchConfig(start_from="fitted", output_dir=str(output), **overrides)
        discovery = discover_fitted_inputs(str(folder), config.alps_method)
        return config, _subject(discovery.paths), discovery

    def test_a_complete_folder_passes(self, tmp_path):
        folder = make_folder(tmp_path)

        config, subject, discovery = self._run(folder, tmp_path / "out")

        inspection = check_fitted_run(config, subject, discovery)

        assert inspection.reuses_warp is True

    def test_a_missing_file_is_named(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=("FA", "V1"))
        config, subject, discovery = self._run(folder, tmp_path / "out", alps_method="ALPS-LAB")

        with pytest.raises(FittedMapsError, match=r"\*_tensor\.nii\.gz"):
            check_fitted_run(config, subject, discovery)

    def test_a_missing_role_is_named_without_a_discovery(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=("FA", "V1"))
        config, subject, _ = self._run(folder, tmp_path / "out", alps_method="ALPS-LAB")

        with pytest.raises(FittedMapsError, match="missing: tensor"):
            check_fitted_run(config, subject)

    def test_an_ambiguous_file_names_its_matches(self, tmp_path):
        folder = make_folder(tmp_path)
        (folder / "other_V1.nii.gz").write_bytes(b"")
        config, subject, discovery = self._run(folder, tmp_path / "out")

        with pytest.raises(FittedMapsError, match=r"other_V1\.nii\.gz"):
            check_fitted_run(config, subject, discovery)

    def test_a_header_problem_names_the_file(self, tmp_path):
        folder = make_folder(tmp_path)
        save_map(folder / "scan7_tensor.nii.gz", volumes=3)
        config, subject, discovery = self._run(folder, tmp_path / "out")

        for found in (discovery, None):
            with pytest.raises(FittedMapsError, match=r"scan7_tensor\.nii\.gz.*6 volumes"):
                check_fitted_run(config, subject, found)

    def test_a_folder_without_a_warp_passes_when_it_holds_the_dwi(self, tmp_path):
        folder = make_folder(tmp_path, warp=False)
        config, subject, discovery = self._run(folder, tmp_path / "out")

        inspection = check_fitted_run(config, subject, discovery)

        assert inspection.reuses_warp is False

    def test_neither_a_warp_nor_the_dwi_names_every_missing_file(self, tmp_path):
        folder = make_folder(tmp_path, warp=False, dwi=())
        config, subject, discovery = self._run(folder, tmp_path / "out")

        with pytest.raises(FittedMapsError) as refusal:
            check_fitted_run(config, subject, discovery)

        message = str(refusal.value)
        for pattern in ("*_dwi_preproc.nii.gz", "*_bvecs_preproc", "*_bvals_preproc"):
            assert f"missing: {pattern}" in message
        assert "jhu2subject_warp_coef" in message

    def test_two_warps_are_refused_whatever_else_the_folder_holds(self, tmp_path):
        folder = make_folder(tmp_path)
        for name in DWI_NAMES:  # everything a registration would need is there too
            (folder / f"scan7_{name}").write_bytes(b"")
        (folder / "registration" / f"old_{WARP}.nii.gz").write_bytes(b"")
        config, subject, discovery = self._run(folder, tmp_path / "out")

        with pytest.raises(FittedMapsError, match="ambiguous"):
            check_fitted_run(config, subject, discovery)

    @pytest.mark.parametrize("where", ["folder", "parent", "inside"])
    def test_output_must_not_be_the_source(self, tmp_path, where):
        folder = make_folder(tmp_path)
        output = {"folder": folder, "parent": folder.parent, "inside": folder / "results"}[where]
        config, subject, discovery = self._run(folder, output)

        with pytest.raises(FittedMapsError, match="output directory"):
            check_fitted_run(config, subject, discovery)

    @pytest.mark.parametrize("role", ["FA", "tensor", "warp"])
    @pytest.mark.parametrize("where", ["folder", "parent", "inside"])
    def test_output_must_not_be_any_source_directory(self, tmp_path, role, where):
        inputs = scattered_inputs(tmp_path)
        source = Path(inputs[role]).parent
        output = {"folder": source, "parent": source.parent, "inside": source / "results"}[where]
        config = BatchConfig(start_from="fitted", output_dir=str(output))

        with pytest.raises(FittedMapsError, match="output directory"):
            check_fitted_run(config, _subject(inputs))

    def test_no_inputs_given(self, tmp_path):
        config = BatchConfig(start_from="fitted", output_dir=str(tmp_path / "out"))

        with pytest.raises(FittedMapsError, match="missing: FA"):
            check_fitted_run(config, _subject({}))

    def test_a_subject_folder_linked_to_the_source_is_refused(self, tmp_path):
        folder = make_folder(tmp_path)
        output = tmp_path / "out"
        output.mkdir()
        (output / "sub-01").symlink_to(folder, target_is_directory=True)
        config, subject, discovery = self._run(folder, output)

        with pytest.raises(FittedMapsError, match="output directory"):
            check_fitted_run(config, subject, discovery)


class TestOutputEntersFittedInputs:
    """The refusal rule on its own, for a front end that reports it before Run."""

    @pytest.mark.parametrize("where", ["folder", "parent", "inside"])
    def test_names_the_directory_results_would_land_in(self, tmp_path, where):
        inputs = scattered_inputs(tmp_path)
        source = tmp_path / "elsewhere" / "tensors"
        output = {"folder": source, "parent": source.parent, "inside": source / "results"}[where]

        assert output_enters_fitted_inputs(str(output), inputs, "sub-01") == str(source)

    def test_none_for_an_output_directory_elsewhere(self, tmp_path):
        inputs = scattered_inputs(tmp_path)

        assert output_enters_fitted_inputs(str(tmp_path / "out"), inputs, "sub-01") is None

    def test_none_for_a_sibling_of_the_source_directories(self, tmp_path):
        """``tmp_path`` is the parent of maps/ and reg/, but out/ beside them is not."""
        inputs = scattered_inputs(tmp_path)

        assert output_enters_fitted_inputs(str(tmp_path / "out"), inputs, "sub-01") is None
        assert output_enters_fitted_inputs(str(tmp_path), inputs, "sub-01") is not None

    @pytest.mark.parametrize(
        "output, inputs", [("", {"FA": "/data/fitted/x_FA.nii.gz"}), ("/out", {})]
    )
    def test_none_until_both_are_given(self, output, inputs):
        """An empty field is not the working directory."""
        assert output_enters_fitted_inputs(output, inputs, "sub-01") is None


class TestFolderExpansion:
    """expand_fitted_folders(): the subject folders a picked folder stands for (PRD 0031 decision 6)."""

    def test_a_folder_the_fa_pattern_matches_in_is_one_subject(self, tmp_path):
        folder = make_folder(tmp_path)

        assert expand_fitted_folders(str(folder)) == (str(folder),)

    def test_otherwise_every_folder_directly_inside_is_a_subject(self, tmp_path):
        parent = tmp_path / "study"
        for name in ("sub-02", "sub-01"):
            (parent / name).mkdir(parents=True)
            save_map(parent / name / "scan_FA.nii.gz")
        (parent / "notes.txt").write_text("")

        assert expand_fitted_folders(str(parent)) == (
            str(parent / "sub-01"),
            str(parent / "sub-02"),
        )

    def test_a_folder_inside_with_no_matches_is_still_a_subject(self, tmp_path):
        """A subject named entirely another way never drops out silently."""
        parent = tmp_path / "study"
        (parent / "sub-01").mkdir(parents=True)
        save_map(parent / "sub-01" / "scan_FA.nii.gz")
        (parent / "logs").mkdir()

        assert expand_fitted_folders(str(parent)) == (str(parent / "logs"), str(parent / "sub-01"))

    def test_the_fa_pattern_given_decides_not_the_default(self, tmp_path):
        folder = tmp_path / "sub-01"
        (folder / "registration").mkdir(parents=True)
        save_map(folder / "fa.nii.gz")

        assert expand_fitted_folders(str(folder)) == (str(folder / "registration"),)
        assert expand_fitted_folders(str(folder), {"FA": "fa.nii.gz"}) == (str(folder),)

    def test_a_folder_with_no_fa_and_nothing_inside_is_itself_the_subject(self, tmp_path):
        """The pick is listed, with its issue, not dropped."""
        folder = tmp_path / "sub-01"
        folder.mkdir()
        (folder / "notes.txt").write_text("")

        assert expand_fitted_folders(str(folder)) == (str(folder),)

    def test_a_folder_that_does_not_exist_is_nothing(self, tmp_path):
        assert expand_fitted_folders(str(tmp_path / "absent")) == ()

    def test_registration_patterns_resolve_inside_each_folder(self, tmp_path):
        parent = tmp_path / "study"
        for name in ("sub-01", "sub-02"):
            registration = parent / name / "registration"
            registration.mkdir(parents=True)
            save_map(parent / name / f"{name}_FA.nii.gz")
            (registration / f"{name}_{WARP}.nii.gz").write_bytes(b"")

        folders = expand_fitted_folders(str(parent))

        assert [discover_fitted_inputs(f, "ALPS-LAB").warp.path for f in folders] == [
            str(parent / name / "registration" / f"{name}_{WARP}.nii.gz")
            for name in ("sub-01", "sub-02")
        ]
