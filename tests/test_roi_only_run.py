"""
An ROI-only run, driven from the batch route across the ToolRunner seam.

The fitted inputs are small real volumes, so ROI placement and ALPS
calculation run for real. The only thing faked is the toolchain: every external
command goes to a recording runner, which stands in for ``applywarp`` by writing
a transformed template with a few voxels set.
"""

import csv
import hashlib
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from dti_alps.cli.run import _results_from_markers as results_from_markers
from dti_alps.cli.run import partition_for_resume
from dti_alps.gui.form_model import FittedFolder, FormState, build_batch_state, fitted_subjects
from dti_alps.processing.batch import BatchRunner
from dti_alps.processing.config_io import protocol_hash
from dti_alps.processing.discovery import SubjectFiles, SubjectIdCollisionError
from dti_alps.processing.fitted_maps import (
    FittedMapsError,
    discover_fitted_inputs,
    expand_fitted_folders,
)
from dti_alps.processing.messages import Log, Stage, SubjectComplete, SubjectStart
from dti_alps.processing.registration.fsl import FSLRegistration
from dti_alps.processing.results_layout import read_alps_csv, read_completion_marker
from dti_alps.processing.state import BatchConfig, BatchState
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

EARLY_STAGE_TOOLS = {"dwidenoise", "mrdegibbs", "dwifslpreproc", "dwi2tensor", "tensor2metric"}
REGISTRATION_TOOLS = {"dwi2mask", "dwiextract", "mrmath", "fslmaths", "flirt", "fnirt", "invwarp"}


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


@pytest.fixture
def fsl_present(monkeypatch, tmp_path):
    """Get ROI placement past its FSL-presence gate without FSL installed."""
    monkeypatch.setattr(FSLRegistration, "_get_fsl_bin_dir", lambda self: tmp_path / "fslbin")


@pytest.fixture
def registration_ready(monkeypatch, tmp_path, fsl_present):
    """Get registration past its tool and template gates without FSL or MRtrix3."""
    monkeypatch.setattr(FSLRegistration, "check_available", lambda self: (True, []))
    monkeypatch.setattr(
        FSLRegistration, "get_template_path", lambda self: tmp_path / "JHU-ICBM-FA-1mm.nii.gz"
    )


def run_fitted(inputs, output, runner=None, **config_overrides):
    """
    Run a batch of one subject carrying ``inputs``.

    Returns (success, state, runner, messages).
    """
    config = BatchConfig(start_from="fitted", output_dir=str(output), **config_overrides)
    source = Path(inputs.get("FA", "")).parent
    subject = SubjectFiles(folder_path=str(source), subject_id=SUBJECT, fitted_inputs=inputs)
    state = BatchState(config=config, subjects=[subject])
    fake = runner or RegisteringToolRunner()
    messages = []
    success = BatchRunner(state, progress_callback=messages.append, runner=fake).run_batch()
    return success, state, fake, messages


def run_roi_only(folder, output, runner=None, **config_overrides):
    """
    Run a batch of one from ``folder``: its files, found by the default patterns.

    Returns (success, state, runner, messages).
    """
    alps_method = config_overrides.get("alps_method", BatchConfig().alps_method)
    inputs = discover_fitted_inputs(str(folder), alps_method).paths
    return run_fitted(inputs, output, runner, **config_overrides)


def logs(messages) -> str:
    return "\n".join(m.text for m in messages if isinstance(m, Log))


@pytest.mark.usefixtures("fsl_present")
class TestRoiOnlyRunReusingAWarp:
    def test_writes_an_ordinary_results_folder(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        success, state, _, messages = run_roi_only(folder, output)

        assert success, logs(messages)
        marker = read_completion_marker(output / SUBJECT)
        assert marker.status == "completed"
        assert marker.protocol_hash == protocol_hash(state.config)
        assert set(marker.alps_by_shape) == {"rois", "rois_adaptive"}

        table = read_alps_csv(output / "alps_results.csv")
        assert table.method == "Both"
        row = table.rows[SUBJECT]
        assert row.status == "completed"
        assert row.lab_combined is not None and row.pas_combined is not None

        for roi_dir in ("rois", "rois_adaptive"):
            for name in ROI_CENTRES:
                assert (output / SUBJECT / roi_dir / f"{SUBJECT}_{name}.nii.gz").is_file()

    def test_the_result_is_accepted_by_the_viewer_the_report_and_reanalysis(
        self, tmp_path, monkeypatch
    ):
        from dti_alps.gui.viewer_model import SessionView, ViewerModel
        from dti_alps.processing import reanalysis
        from dti_alps.processing.report import generate_reports

        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"
        run_roi_only(folder, output)

        session = ViewerModel().load_session(output)
        assert isinstance(session, SessionView)
        assert [s.subject_id for s in session.subjects] == [SUBJECT]
        assert session.subjects[0].brain_mask_path is not None

        assert set(generate_reports(str(output))) == {"rois", "rois_adaptive"}

        monkeypatch.setattr(reanalysis, "_get_fsl_bin_dir", lambda: tmp_path / "fslbin")
        results = reanalysis.run_reanalysis(
            output_dir=str(output),
            roi_shape=reanalysis.ROIShape(shape_type="sphere", sphere_radius=3.0),
            roi_method="Standard",
            runner=WarpingToolRunner(),
        )
        assert [(r.subject_id, r.status) for r in results] == [(SUBJECT, "completed")]

    def test_results_csv_keeps_todays_columns(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        run_roi_only(folder, output, alps_method="ALPS-LAB")

        with open(output / "alps_results.csv", newline="") as f:
            header = next(csv.reader(f))
        assert header == [
            "Filename",
            "Left Hemisphere ALPS-LAB",
            "Right Hemisphere ALPS-LAB",
            "Combined ALPS-LAB",
            "Status",
            "Error",
        ]

    def test_issues_only_the_template_transforms(self, tmp_path):
        folder = make_fitted_folder(tmp_path)

        success, _, fake, messages = run_roi_only(folder, tmp_path / "out")

        assert success, logs(messages)
        issued = [Path(cmd[0]).name for cmd in fake.calls]
        assert not set(issued) & (EARLY_STAGE_TOOLS | REGISTRATION_TOOLS)
        # One transform per template: regenerated once, then cached across passes.
        assert issued == ["applywarp"] * 4

    def test_no_early_stage_is_announced(self, tmp_path):
        folder = make_fitted_folder(tmp_path)

        _, _, _, messages = run_roi_only(folder, tmp_path / "out")

        assert {m.stage for m in messages if isinstance(m, Stage)} == {"roi", "results"}

    def test_imported_files_carry_the_subject_id(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        subject_dir = tmp_path / "out" / SUBJECT

        run_roi_only(folder, tmp_path / "out")

        for suffix in ("FA", "tensor", "V1", "L2", "L3", "V2", "V3"):
            source = folder / f"scan7_{suffix}.nii.gz"
            imported = subject_dir / f"{SUBJECT}_{suffix}.nii.gz"
            assert imported.read_bytes() == source.read_bytes()
        for name in ("jhu2subject_warp_coef", "brain_mask"):
            assert (subject_dir / "registration" / f"{SUBJECT}_{name}.nii.gz").is_file()
        assert not list(subject_dir.rglob("scan7_*"))

    @pytest.mark.parametrize("method", ["ALPS-PAS", "Both"])
    def test_pas_maps_are_copied_when_the_method_needs_them(self, tmp_path, method):
        folder = make_fitted_folder(tmp_path)

        run_roi_only(folder, tmp_path / "out", alps_method=method)

        for suffix in ("L2", "L3", "V2", "V3"):
            assert (tmp_path / "out" / SUBJECT / f"{SUBJECT}_{suffix}.nii.gz").is_file()

    def test_pas_maps_are_not_copied_for_alps_lab(self, tmp_path):
        folder = make_fitted_folder(tmp_path)

        success, _, _, messages = run_roi_only(folder, tmp_path / "out", alps_method="ALPS-LAB")

        assert success, logs(messages)
        for suffix in ("L2", "L3", "V2", "V3"):
            assert not (tmp_path / "out" / SUBJECT / f"{SUBJECT}_{suffix}.nii.gz").exists()

    def test_pas_maps_from_an_earlier_run_do_not_reach_an_alps_lab_run(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        run_roi_only(folder, output, alps_method="Both")
        run_roi_only(folder, output, alps_method="ALPS-LAB")

        assert not (output / SUBJECT / f"{SUBJECT}_L2.nii.gz").exists()

    def test_the_fitted_maps_folder_is_untouched(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        before = snapshot(folder)

        run_roi_only(folder, tmp_path / "out")

        assert snapshot(folder) == before

    def test_the_log_shows_the_import_and_the_warp_reuse(self, tmp_path):
        folder = make_fitted_folder(tmp_path)

        _, _, _, messages = run_roi_only(folder, tmp_path / "out")

        text = logs(messages)
        for source in discover_fitted_inputs(str(folder), "ALPS-LAB").paths.values():
            assert source in text
        assert "Reusing the imported registration warp" in text

    def test_a_missing_brain_mask_is_tolerated(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        (folder / "registration" / "scan7_brain_mask.nii.gz").unlink()

        success, _, _, messages = run_roi_only(folder, tmp_path / "out")

        assert success, logs(messages)

    def test_two_brain_masks_are_not_guessed_between(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        save_image(folder / "registration" / "other_brain_mask.nii.gz", np.ones(GRID))
        output = tmp_path / "out"

        success, _, _, messages = run_roi_only(folder, output)

        assert success, logs(messages)
        assert not (output / SUBJECT / "registration" / f"{SUBJECT}_brain_mask.nii.gz").exists()
        assert "brain mask" in logs(messages)


@pytest.mark.usefixtures("registration_ready")
class TestRoiOnlyRunWithoutAWarp:
    def test_registers_then_completes_with_alps_values(self, tmp_path):
        folder = make_fitted_folder(tmp_path, warp=False)
        output = tmp_path / "out"

        success, _, fake, messages = run_roi_only(folder, output)

        assert success, logs(messages)
        issued = [Path(cmd[0]).name for cmd in fake.calls]
        assert issued == ["dwi2mask", "fslmaths", "flirt", "fnirt", "invwarp", *["applywarp"] * 4]
        row = read_alps_csv(output / "alps_results.csv").rows[SUBJECT]
        assert row.status == "completed"
        assert row.lab_combined is not None and row.pas_combined is not None
        assert read_completion_marker(output / SUBJECT).status == "completed"

    def test_a_warp_in_the_folder_that_is_not_a_fitted_input_is_not_read(self, tmp_path):
        """Warp reuse off: the front end leaves the warp and mask out, and the run registers."""
        folder = make_fitted_folder(tmp_path, warp=False)
        (folder / "registration").mkdir()
        warp = folder / "registration" / "scan7_jhu2subject_warp_coef.nii.gz"
        mask = folder / "registration" / "scan7_brain_mask.nii.gz"
        save_image(warp, np.zeros(GRID))
        save_image(mask, np.ones(GRID))
        inputs = discover_fitted_inputs(str(folder), BatchConfig().alps_method).paths
        for role in ("warp", "brain_mask"):
            del inputs[role]

        success, _, fake, messages = run_fitted(inputs, tmp_path / "out")

        assert success, logs(messages)
        issued = [Path(cmd[0]).name for cmd in fake.calls]
        assert issued == ["dwi2mask", "fslmaths", "flirt", "fnirt", "invwarp", *["applywarp"] * 4]
        assert str(warp) not in logs(messages) and str(mask) not in logs(messages)

    def test_the_dwi_and_gradients_are_read_in_place(self, tmp_path):
        folder = make_fitted_folder(tmp_path, warp=False)
        output = tmp_path / "out"

        _, _, fake, _ = run_roi_only(folder, output)

        (mask_cmd,) = [cmd for cmd in fake.calls if cmd[0] == "dwi2mask"]
        assert mask_cmd[1] == str(folder / "scan7_dwi_preproc.nii.gz")
        gradients = mask_cmd[mask_cmd.index("-fslgrad") + 1 :][:2]
        assert gradients == [
            str(folder / "scan7_bvecs_preproc"),
            str(folder / "scan7_bvals_preproc"),
        ]
        assert Path(mask_cmd[2]).parent == output / SUBJECT / "registration"
        for pattern in ("*dwi_preproc*", "*bvecs_preproc*", "*bvals_preproc*"):
            assert not list(output.rglob(pattern))

    def test_the_fitted_maps_folder_is_untouched(self, tmp_path):
        folder = make_fitted_folder(tmp_path, warp=False)
        before = snapshot(folder)

        success, _, _, messages = run_roi_only(folder, tmp_path / "out")

        assert success, logs(messages)
        assert snapshot(folder) == before

    def test_retention_flags_never_reach_the_source_dwi(self, tmp_path):
        from dti_alps.processing.state import OutputConfig

        folder = make_fitted_folder(tmp_path, warp=False)
        before = snapshot(folder)

        success, _, _, messages = run_roi_only(
            folder,
            tmp_path / "out",
            output_config=OutputConfig(preprocessed_dwi=False, preprocessed_bvecs=False),
        )

        assert success, logs(messages)
        assert snapshot(folder) == before

    def test_registration_is_announced_as_a_stage(self, tmp_path):
        folder = make_fitted_folder(tmp_path, warp=False)

        _, _, _, messages = run_roi_only(folder, tmp_path / "out")

        stages = {m.stage for m in messages if isinstance(m, Stage)}
        assert stages == {"registration", "roi", "results"}
        assert "no registration warp" in logs(messages)

    def test_a_failed_registration_fails_the_subject(self, tmp_path):
        folder = make_fitted_folder(tmp_path, warp=False)
        output = tmp_path / "out"
        fake = RegisteringToolRunner().on(lambda c: Path(c[0]).name == "fnirt", returncode=1)

        success, state, _, _ = run_roi_only(folder, output, fake)

        assert success is False
        assert state.results[0].status == "failed"
        assert "applywarp" not in [Path(cmd[0]).name for cmd in fake.calls]

    def test_a_warp_left_by_an_earlier_run_does_not_survive_a_failed_registration(self, tmp_path):
        with_warp = make_fitted_folder(tmp_path / "a")
        without = make_fitted_folder(tmp_path / "b", warp=False)
        output = tmp_path / "out"
        run_roi_only(with_warp, output)
        earlier_warp = output / SUBJECT / "registration" / f"{SUBJECT}_jhu2subject_warp_coef.nii.gz"
        assert earlier_warp.is_file()
        fake = RegisteringToolRunner().on(lambda c: Path(c[0]).name == "fnirt", returncode=1)

        success, _, _, _ = run_roi_only(without, output, fake)

        assert success is False
        assert not earlier_warp.exists()


@pytest.mark.usefixtures("fsl_present")
class TestTensorOrder:
    def test_an_fsl_order_tensor_fails_the_subject(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        tensor = folder / "scan7_tensor.nii.gz"
        save_image(tensor, nib.load(tensor).get_fdata()[..., FSL_ORDER])

        success, state, fake, messages = run_roi_only(folder, tmp_path / "out")

        assert success is False
        assert state.results[0].status == "failed"
        assert state.results[0].alps_lab_bilateral is None
        assert "FSL component order" in logs(messages)
        assert fake.calls == []
        assert not any(isinstance(m, Stage) for m in messages)

    def test_an_fsl_order_tensor_declared_so_is_imported_in_mrtrix_order(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        tensor = folder / "scan7_tensor.nii.gz"
        mrtrix = nib.load(tensor).get_fdata()
        save_image(tensor, mrtrix[..., FSL_ORDER])
        source = tensor.read_bytes()
        output = tmp_path / "out"

        success, state, _, messages = run_roi_only(folder, output, tensor_order="fsl")

        assert success, logs(messages)
        assert state.results[0].status == "completed"
        imported = nib.load(output / SUBJECT / f"{SUBJECT}_tensor.nii.gz")
        np.testing.assert_array_equal(imported.get_fdata(), mrtrix.astype(np.float32))
        np.testing.assert_array_equal(imported.affine, AFFINE)
        assert tensor.read_bytes() == source
        assert "rewritten into MRtrix order" in logs(messages)

    def test_fsl_order_gives_the_alps_values_mrtrix_order_does(self, tmp_path):
        as_mrtrix = make_fitted_folder(tmp_path / "a")
        as_fsl = make_fitted_folder(tmp_path / "b")
        tensor = as_fsl / "scan7_tensor.nii.gz"
        save_image(tensor, nib.load(tensor).get_fdata()[..., FSL_ORDER])

        _, mrtrix_state, _, _ = run_roi_only(as_mrtrix, tmp_path / "out_a")
        _, fsl_state, _, _ = run_roi_only(as_fsl, tmp_path / "out_b", tensor_order="fsl")

        mrtrix_result, fsl_result = mrtrix_state.results[0], fsl_state.results[0]
        assert fsl_result.alps_lab_bilateral is not None
        assert fsl_result.alps_lab_bilateral == mrtrix_result.alps_lab_bilateral

    def test_an_mrtrix_order_tensor_declared_fsl_fails_the_subject(self, tmp_path):
        folder = make_fitted_folder(tmp_path)

        success, state, fake, messages = run_roi_only(folder, tmp_path / "out", tensor_order="fsl")

        assert success is False
        assert state.results[0].status == "failed"
        assert "choose MRtrix3 tensor order" in logs(messages)
        assert fake.calls == []

    def test_the_fsl_order_refusal_names_the_fsl_choice(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        tensor = folder / "scan7_tensor.nii.gz"
        save_image(tensor, nib.load(tensor).get_fdata()[..., FSL_ORDER])

        _, _, _, messages = run_roi_only(folder, tmp_path / "out")

        assert "choose FSL tensor order" in logs(messages)

    def test_the_expected_order_passes_and_the_run_completes(self, tmp_path):
        folder = make_fitted_folder(tmp_path)

        success, state, _, messages = run_roi_only(folder, tmp_path / "out")

        assert success is True
        assert state.results[0].status == "completed"
        assert "FSL component order" not in logs(messages)

    def test_a_few_voxels_that_are_not_numbers_do_not_fail_the_check(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        tensor = folder / "scan7_tensor.nii.gz"
        data = nib.load(tensor).get_fdata()
        data[0, 0, 0] = np.nan
        save_image(tensor, data)

        _, _, _, messages = run_roi_only(folder, tmp_path / "out")

        assert "FSL component order" not in logs(messages)

    def test_an_fa_map_of_several_volumes_fails_the_subject_by_name(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        save_image(folder / "scan7_FA.nii.gz", np.full((*GRID, 2), 0.5))

        success, _, _, messages = run_roi_only(folder, tmp_path / "out")

        assert success is False
        assert "sub-01_FA.nii.gz" in logs(messages)


# The brain inside the grid; every ROI centre lies in it.
BRAIN = (slice(2, 18), slice(2, 18), slice(2, 10))


def brain_mask() -> np.ndarray:
    mask = np.zeros(GRID)
    mask[BRAIN] = 1
    return mask


def add_noisy_background(folder, prefix="scan7"):
    """
    Make the FA map unmasked, as ``tensor2metric`` writes it without ``-mask``.

    Outside the brain the fit is to noise: FA is high and the diagonal components
    take either sign, in most of the grid's voxels.
    """
    outside = brain_mask() == 0
    fa_path = folder / f"{prefix}_FA.nii.gz"
    fa = nib.load(fa_path).get_fdata()
    fa[outside] = 0.9
    save_image(fa_path, fa)

    tensor_path = folder / f"{prefix}_tensor.nii.gz"
    tensor = nib.load(tensor_path).get_fdata()
    noise = np.random.default_rng(1).uniform(-1e-4, 1e-4, tensor.shape)
    tensor[outside] = noise[outside]
    save_image(tensor_path, tensor)


class BrainMaskingToolRunner(RegisteringToolRunner):
    """``dwi2mask`` writes a mask of the brain alone, not of the whole grid."""

    def run(self, cmd, *, on_line=None, cancel_check=None):
        result = super().run(cmd, on_line=on_line, cancel_check=cancel_check)
        if Path(cmd[0]).name == "dwi2mask":
            save_image(cmd[2], brain_mask())
        return result


def run_roi_only_masked(folder, output):
    """``run_roi_only``, with registration making a brain-only mask."""
    return run_roi_only(folder, output, BrainMaskingToolRunner())


@pytest.mark.usefixtures("fsl_present")
class TestTensorOrderInsideTheBrainMask:
    """The check looks at the brain, not at every voxel an unmasked FA map calls tissue."""

    def test_an_unmasked_fa_map_passes_with_the_imported_mask(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        save_image(folder / "registration" / "scan7_brain_mask.nii.gz", brain_mask())
        add_noisy_background(folder)

        success, state, _, messages = run_roi_only(folder, tmp_path / "out")

        assert success, logs(messages)
        assert state.results[0].status == "completed"

    def test_an_fsl_order_tensor_still_fails_inside_the_imported_mask(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        save_image(folder / "registration" / "scan7_brain_mask.nii.gz", brain_mask())
        tensor = folder / "scan7_tensor.nii.gz"
        save_image(tensor, nib.load(tensor).get_fdata()[..., FSL_ORDER])
        add_noisy_background(folder)

        success, _, fake, messages = run_roi_only(folder, tmp_path / "out")

        assert success is False
        assert "FSL component order" in logs(messages)
        assert fake.calls == []

    def test_a_mask_on_another_grid_fails_the_subject_by_name(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        save_image(folder / "registration" / "scan7_brain_mask.nii.gz", np.ones((4, 4, 4)))

        success, _, fake, messages = run_roi_only(folder, tmp_path / "out")

        assert success is False
        assert "sub-01_brain_mask.nii.gz" in logs(messages)
        assert fake.calls == []

    def test_without_a_mask_the_check_falls_back_to_fa_alone(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        (folder / "registration" / "scan7_brain_mask.nii.gz").unlink()
        tensor = folder / "scan7_tensor.nii.gz"
        save_image(tensor, nib.load(tensor).get_fdata()[..., FSL_ORDER])

        success, _, _, messages = run_roi_only(folder, tmp_path / "out")

        assert success is False
        assert "no brain mask" in logs(messages)
        assert "FSL component order" in logs(messages)


@pytest.mark.usefixtures("registration_ready")
class TestTensorOrderAfterRegistration:
    """Without a warp, the mask is registration's, so the check runs after it."""

    def test_an_unmasked_fa_map_passes_with_the_registration_mask(self, tmp_path):
        folder = make_fitted_folder(tmp_path, warp=False)
        add_noisy_background(folder)

        success, state, _, messages = run_roi_only_masked(folder, tmp_path / "out")

        assert success, logs(messages)
        assert state.results[0].status == "completed"

    def test_an_fsl_order_tensor_fails_before_roi_placement(self, tmp_path):
        folder = make_fitted_folder(tmp_path, warp=False)
        tensor = folder / "scan7_tensor.nii.gz"
        save_image(tensor, nib.load(tensor).get_fdata()[..., FSL_ORDER])
        add_noisy_background(folder)

        success, state, fake, messages = run_roi_only_masked(folder, tmp_path / "out")

        assert success is False
        assert state.results[0].status == "failed"
        assert "FSL component order" in logs(messages)
        tools = [Path(cmd[0]).name for cmd in fake.calls]
        assert "dwi2mask" in tools
        assert "applywarp" not in tools


class TestRefusedBeforeAnythingIsWritten:
    def test_neither_a_warp_nor_the_dwi(self, tmp_path):
        folder = make_fitted_folder(tmp_path, warp=False)
        for path in folder.glob("scan7_*_preproc*"):
            path.unlink()
        output = tmp_path / "out"

        with pytest.raises(FittedMapsError) as refusal:
            run_roi_only(folder, output)

        for role in ("dwi_preproc", "bvecs_preproc", "bvals_preproc"):
            assert f"missing: {role}" in str(refusal.value)
        assert not output.exists()

    def test_an_incomplete_folder(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        (folder / "scan7_tensor.nii.gz").unlink()
        output = tmp_path / "out"

        with pytest.raises(FittedMapsError, match="tensor"):
            run_roi_only(folder, output)

        assert not output.exists()

    @pytest.mark.parametrize("where", ["folder", "parent"])
    def test_output_that_is_the_source(self, tmp_path, where):
        folder = make_fitted_folder(tmp_path)
        before = snapshot(folder.parent)

        with pytest.raises(FittedMapsError, match="output directory"):
            run_roi_only(folder, folder if where == "folder" else folder.parent)

        assert snapshot(folder.parent) == before

    def test_a_subject_folder_linked_to_the_source(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"
        output.mkdir()
        (output / SUBJECT).symlink_to(folder, target_is_directory=True)
        before = snapshot(folder)

        with pytest.raises(FittedMapsError, match="output directory"):
            run_roi_only(folder, output)

        assert snapshot(folder) == before


def scatter(folder: Path, root: Path) -> dict[str, str]:
    """
    Move a fitted-maps folder's files into three directories under ``root``
    and return them as fitted inputs: FA and the eigen maps stay where they
    were, the tensor goes to ``tensors/dt/`` and registration's files (the warp
    and mask, or the preprocessed DWI and gradients) to ``reg/``.
    """
    inputs = discover_fitted_inputs(str(folder), "Both").paths
    for role, path in inputs.items():
        if role == "tensor":
            target = root / "tensors" / "dt" / "tensor_mrtrix.nii.gz"
        elif role in ("FA", "V1", "V2", "V3", "L2", "L3"):
            continue
        else:
            target = root / "reg" / Path(path).name
        target.parent.mkdir(parents=True, exist_ok=True)
        Path(path).rename(target)
        inputs[role] = str(target)
    return inputs


@pytest.mark.usefixtures("registration_ready")
class TestFittedInputsAcrossDirectories:
    """No one folder holds the run's input: each role is its own path."""

    @pytest.mark.parametrize("warp", [True, False])
    def test_the_run_succeeds_and_reads_every_directory_only(self, tmp_path, warp):
        inputs = scatter(make_fitted_folder(tmp_path, warp=warp), tmp_path)
        sources = {str(Path(path).parent) for path in inputs.values()}
        assert len(sources) == 3
        before = {source: snapshot(Path(source)) for source in sources}
        output = tmp_path / "out"

        success, state, _, messages = run_fitted(inputs, output, alps_method="Both")

        assert success, logs(messages)
        assert state.results[0].alps_lab_bilateral is not None
        assert (output / SUBJECT / f"{SUBJECT}_tensor.nii.gz").is_file()
        assert {source: snapshot(Path(source)) for source in sources} == before

    @pytest.mark.parametrize("warp", [True, False])
    def test_the_run_log_names_every_source_path(self, tmp_path, warp):
        inputs = scatter(make_fitted_folder(tmp_path, warp=warp), tmp_path)

        _, _, _, messages = run_fitted(inputs, tmp_path / "out", alps_method="Both")

        text = logs(messages)
        for path in inputs.values():
            assert path in text

    def test_output_that_is_the_parent_of_the_tensors_directory_is_refused(self, tmp_path):
        """Not FA's directory or its parent: the rule holds for every source."""
        inputs = scatter(make_fitted_folder(tmp_path), tmp_path)
        output = tmp_path / "tensors"
        before = snapshot(tmp_path)

        with pytest.raises(FittedMapsError, match="output directory"):
            run_fitted(inputs, output)

        assert snapshot(tmp_path) == before

    def test_one_file_given_for_two_roles_is_copied_for_each(self, tmp_path):
        inputs = scatter(make_fitted_folder(tmp_path), tmp_path)
        inputs["L3"] = inputs["L2"]
        output = tmp_path / "out"

        success, _, _, messages = run_fitted(inputs, output, alps_method="Both")

        assert success, logs(messages)
        for role in ("L2", "L3"):
            assert (output / SUBJECT / f"{SUBJECT}_{role}.nii.gz").is_file()


def uncompress(path: str) -> str:
    """Replace a ``.nii.gz`` file with the same image as an uncompressed ``.nii``."""
    target = path.removesuffix(".gz")
    nib.save(nib.load(path), target)
    Path(path).unlink()
    return target


@pytest.mark.usefixtures("fsl_present")
class TestUncompressedFittedInputs:
    """A ``.nii`` source is gzip-compressed on import; the source is only read."""

    def run_with_nii_fa_and_tensor(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        inputs = discover_fitted_inputs(str(folder), "Both").paths
        for role in ("FA", "tensor"):
            inputs[role] = uncompress(inputs[role])
        before = snapshot(folder)
        output = tmp_path / "out"
        success, state, _, messages = run_fitted(inputs, output)
        return success, state, messages, inputs, before, output / SUBJECT

    def test_the_run_succeeds_and_the_imported_copies_are_gzip_nifti(self, tmp_path):
        success, state, messages, inputs, _, subject_dir = self.run_with_nii_fa_and_tensor(tmp_path)

        assert success, logs(messages)
        assert state.results[0].alps_lab_bilateral is not None
        for role in ("FA", "tensor"):
            imported = subject_dir / f"{SUBJECT}_{role}.nii.gz"
            assert imported.read_bytes()[:2] == b"\x1f\x8b"
            np.testing.assert_array_equal(
                np.asanyarray(nib.load(imported).dataobj),
                np.asanyarray(nib.load(inputs[role]).dataobj),
            )

    def test_the_source_directory_is_byte_identical_afterwards(self, tmp_path):
        _, _, _, inputs, before, _ = self.run_with_nii_fa_and_tensor(tmp_path)

        assert snapshot(Path(inputs["FA"]).parent) == before

    def test_a_gzip_source_is_still_copied_as_is(self, tmp_path):
        _, _, _, inputs, _, subject_dir = self.run_with_nii_fa_and_tensor(tmp_path)

        imported = subject_dir / f"{SUBJECT}_V1.nii.gz"
        assert imported.read_bytes() == Path(inputs["V1"]).read_bytes()


def fitted_subject(folder, subject_id, alps_method="Both") -> SubjectFiles:
    """One subject of an ROI-only run: ``folder``'s files, found by the default patterns."""
    inputs = discover_fitted_inputs(str(folder), alps_method).paths
    return SubjectFiles(folder_path=str(folder), subject_id=subject_id, fitted_inputs=inputs)


def make_cohort(root, ids=("sub-01", "sub-02", "sub-03")) -> list[SubjectFiles]:
    """Several fitted subjects, each in its own folder with its own file prefix and data."""
    return [
        fitted_subject(
            make_fitted_folder(root, prefix=f"scan{n}", subject=subject_id, seed=n), subject_id
        )
        for n, subject_id in enumerate(ids)
    ]


def run_cohort(subjects, output, **config_overrides):
    """Run ``subjects`` as one ROI-only batch; returns (success, state, messages)."""
    config = BatchConfig(start_from="fitted", output_dir=str(output), **config_overrides)
    state = BatchState(config=config, subjects=list(subjects))
    messages = []
    runner = BatchRunner(state, progress_callback=messages.append, runner=RegisteringToolRunner())
    return runner.run_batch(), state, messages


@pytest.mark.usefixtures("fsl_present")
class TestSeveralRoiOnlySubjects:
    """Each subject carries its own fitted inputs (PRD 0031 decisions 4 and 5)."""

    def test_each_subject_gets_its_own_folder_marker_and_csv_row(self, tmp_path):
        subjects = make_cohort(tmp_path)
        output = tmp_path / "out"

        success, state, messages = run_cohort(subjects, output)

        assert success, logs(messages)
        ids = [s.subject_id for s in subjects]
        assert sorted(p.name for p in output.iterdir() if p.is_dir()) == ids
        for subject_id in ids:
            marker = read_completion_marker(output / subject_id)
            assert (marker.subject_id, marker.status) == (subject_id, "completed")
            assert marker.protocol_hash == protocol_hash(state.config)
        csvs = sorted(output.glob("alps_results*.csv"))
        assert len(csvs) == 2  # one per ROI method: Standard and Adaptive
        for csv_path in csvs:
            rows = read_alps_csv(csv_path).rows
            assert list(rows) == ids
            assert {row.status for row in rows.values()} == {"completed"}

    def test_each_subject_is_built_from_its_own_files(self, tmp_path):
        subjects = make_cohort(tmp_path)
        output = tmp_path / "out"

        run_cohort(subjects, output)

        imported = {}
        for subject in subjects:
            subject_id = subject.subject_id
            for role in ("FA", "tensor", "L2"):
                copy = output / subject_id / f"{subject_id}_{role}.nii.gz"
                assert copy.read_bytes() == Path(subject.fitted_inputs[role]).read_bytes()
            imported[subject_id] = (
                output / subject_id / f"{subject_id}_tensor.nii.gz"
            ).read_bytes()
        assert len(set(imported.values())) == len(subjects)
        combined = [
            r.lab_combined for r in read_alps_csv(output / "alps_results.csv").rows.values()
        ]
        assert len(set(combined)) == len(subjects)


@pytest.mark.usefixtures("fsl_present")
class TestRunFromTheFittedFolderList:
    """A picked parent folder, through the form model, to a run (PRD 0031 decisions 1 and 6)."""

    def test_a_parent_of_subject_folders_runs_one_subject_per_folder(self, tmp_path):
        ids = ["sub-01", "sub-02", "sub-03"]
        make_cohort(tmp_path, ids)
        output = tmp_path / "out"
        form = FormState(start_from="fitted", output_dir=str(output), reuse_warp=True)
        folders = tuple(
            FittedFolder(folder, discover_fitted_inputs(folder, "Both"))
            for folder in expand_fitted_folders(str(tmp_path / "fitted"))
        )
        form = replace(form, fitted_folders=folders)

        state = build_batch_state(form, fitted_subjects(form))
        messages = []
        runner = BatchRunner(state, progress_callback=messages.append, runner=WarpingToolRunner())

        assert runner.run_batch(), logs(messages)
        assert sorted(p.name for p in output.iterdir() if p.is_dir()) == ids
        for subject_id in ids:
            assert read_completion_marker(output / subject_id).status == "completed"
        csvs = list(output.glob("alps_results*.csv"))
        assert csvs
        for csv_path in csvs:
            assert list(read_alps_csv(csv_path).rows) == ids


class TestSeveralSubjectsRefusedBeforeAnythingIsWritten:
    """The refusal is checked against every subject, not only the first."""

    @pytest.mark.parametrize("where", ["folder", "parent", "inside"])
    def test_output_that_enters_a_later_subjects_folder(self, tmp_path, where):
        first = make_cohort(tmp_path / "study", ids=("sub-01",))
        later_folder = make_fitted_folder(tmp_path / "elsewhere", subject="sub-02", seed=1)
        subjects = [*first, fitted_subject(later_folder, "sub-02")]
        output = {
            "folder": later_folder,
            "parent": later_folder.parent,
            "inside": later_folder / "results",
        }[where]
        before = snapshot(tmp_path)

        with pytest.raises(FittedMapsError, match="output directory"):
            run_cohort(subjects, output)

        assert snapshot(tmp_path) == before

    def test_a_header_problem_in_a_later_subject(self, tmp_path):
        subjects = make_cohort(tmp_path)
        save_image(subjects[-1].fitted_inputs["tensor"], np.ones((*GRID, 3)))
        output = tmp_path / "out"

        with pytest.raises(FittedMapsError, match=r"scan2_tensor\.nii\.gz.*6 volumes"):
            run_cohort(subjects, output)

        assert not output.exists()

    def test_a_later_subject_with_a_missing_file(self, tmp_path):
        subjects = make_cohort(tmp_path)
        del subjects[1].fitted_inputs["tensor"]
        output = tmp_path / "out"

        with pytest.raises(FittedMapsError, match="missing: tensor"):
            run_cohort(subjects, output)

        assert not output.exists()

    def test_one_subjects_output_folder_linked_to_another_subjects_inputs(self, tmp_path):
        """No subject's results may land in any subject's fitted inputs."""
        subjects = make_cohort(tmp_path)
        output = tmp_path / "out"
        output.mkdir()
        (output / "sub-01").symlink_to(subjects[1].folder_path, target_is_directory=True)
        before = snapshot(tmp_path / "fitted")

        with pytest.raises(FittedMapsError, match="output directory.*sub-01"):
            run_cohort(subjects, output)

        assert snapshot(tmp_path / "fitted") == before
        assert list(output.iterdir()) == [output / "sub-01"]

    def test_two_subjects_with_one_subject_id(self, tmp_path):
        first = make_cohort(tmp_path / "site-a", ids=("sub-01",))
        second = make_cohort(tmp_path / "site-b", ids=("sub-01",))
        output = tmp_path / "out"

        with pytest.raises(SubjectIdCollisionError, match="sub-01"):
            run_cohort([*first, *second], output)

        assert not output.exists()


def run_interrupted(subjects, output, after: int):
    """Run ``subjects`` as one ROI-only batch, cancelled once ``after`` of them finished."""
    config = BatchConfig(start_from="fitted", output_dir=str(output))
    state = BatchState(config=config, subjects=list(subjects))

    def cancel_part_way(message):
        if isinstance(message, SubjectComplete) and message.index == after - 1:
            runner.cancel()

    runner = BatchRunner(state, progress_callback=cancel_part_way, runner=RegisteringToolRunner())
    runner.run_batch()
    return state


@pytest.mark.usefixtures("fsl_present")
class TestResumingSeveralRoiOnlySubjects:
    """What ``--resume`` makes of a batch that was interrupted part-way."""

    def test_subjects_completed_under_this_protocol_are_skipped(self, tmp_path):
        subjects = make_cohort(tmp_path)
        output = tmp_path / "out"
        interrupted = run_interrupted(subjects, output, after=2)
        assert [r.status for r in interrupted.results] == ["completed", "completed", "skipped"]

        done, todo = partition_for_resume(subjects, interrupted.config)

        assert [s.subject_id for s in done] == ["sub-01", "sub-02"]
        assert [s.subject_id for s in todo] == ["sub-03"]

    def test_the_resumed_batch_runs_only_the_rest_and_reports_every_subject(self, tmp_path):
        subjects = make_cohort(tmp_path)
        output = tmp_path / "out"
        config = run_interrupted(subjects, output, after=2).config
        done, todo = partition_for_resume(subjects, config)
        first_run = {s.subject_id: snapshot(output / s.subject_id) for s in done}

        # What `run --resume` does: the rest is the work, the done are seeded as results.
        resumed = BatchState(config=config, subjects=todo)
        resumed.results.extend(results_from_markers(done, config))
        messages = []
        runner = RegisteringToolRunner()
        BatchRunner(resumed, progress_callback=messages.append, runner=runner).run_batch()

        assert [r.status for r in resumed.results] == ["completed"] * 3, logs(messages)
        assert [m.subject_id for m in messages if isinstance(m, SubjectStart)] == ["sub-03"]
        assert {s.subject_id: snapshot(output / s.subject_id) for s in done} == first_run
        assert partition_for_resume(subjects, config) == (subjects, [])
        csvs = sorted(output.glob("alps_results*.csv"))
        assert len(csvs) == 2
        for csv_path in csvs:
            rows = read_alps_csv(csv_path).rows
            assert sorted(rows) == ["sub-01", "sub-02", "sub-03"]
            assert {row.status for row in rows.values()} == {"completed"}
            assert all(row.lab_combined is not None for row in rows.values())

    def test_a_changed_protocol_reprocesses_every_subject(self, tmp_path):
        subjects = make_cohort(tmp_path)
        output = tmp_path / "out"
        run_cohort(subjects[:2], output)
        changed = BatchConfig(start_from="fitted", output_dir=str(output), fa_threshold=0.3)

        assert partition_for_resume(subjects, changed) == ([], subjects)

    def test_where_a_subjects_inputs_are_does_not_change_the_protocol(self, tmp_path):
        """The fitted inputs are run placement: moving them does not undo a completed subject."""
        subjects = make_cohort(tmp_path)
        output = tmp_path / "out"
        _, state, _ = run_cohort(subjects, output)
        (tmp_path / "fitted").rename(tmp_path / "moved")
        moved = [fitted_subject(tmp_path / "moved" / s.subject_id, s.subject_id) for s in subjects]

        assert partition_for_resume(moved, state.config) == (moved, [])
