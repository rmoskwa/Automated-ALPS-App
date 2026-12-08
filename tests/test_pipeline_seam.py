"""
Fake-driven tests for PipelineRunner across the ToolRunner seam.

These assert *external behaviour at the seam* -- the argv each stage issues, and
how a stage reacts to an exit code / missing binary / user cancel -- with no
toolchain installed and nothing written to disk. They never patch ``subprocess``
and never touch the filesystem.

Scope: the pipeline module issues many commands directly via ``_run_command``
(denoise, degibbs, preproc, DTI fitting, eddy/synB0). Since the fsl conversion
landed, the pipeline also forwards its runner into the registration backend, so
the backend's FSL commands cross the same seam -- asserted here by
``test_run_registration_forwards_runner_to_backend`` and exercised end-to-end at
the backend level in ``tests/test_registration_seam.py``. The synB0 and
reanalysis entries still own their own execution until those conversions land.
"""

from dti_alps.processing import registration
from dti_alps.processing.messages import Log
from dti_alps.processing.pipeline import PipelineRunner, PipelineState
from tests.fakes import FakeToolRunner


def _make_state(tmp_path, **overrides) -> PipelineState:
    """Build a minimal, on-disk-free PipelineState with output paths resolved."""
    fields = {
        "dwi_path": "/in/dwi.nii.gz",
        "bvecs_path": "/in/dwi.bvec",
        "bvals_path": "/in/dwi.bval",
        "output_dir": str(tmp_path),
        "output_prefix": "sub",
        **overrides,
    }
    state = PipelineState(**fields)
    state.setup_output_paths()
    return state


def _runner(state, fake):
    """PipelineRunner wired to a fake, collecting log lines into ``.logs``."""
    logs: list[str] = []

    def progress(msg):
        if isinstance(msg, Log):
            logs.append(msg.text)

    runner = PipelineRunner(state, progress_callback=progress, runner=fake)
    runner.logs = logs  # type: ignore[attr-defined]
    return runner


def _find_call(fake, tool):
    """Return the single recorded argv whose program is ``tool``."""
    matches = [c for c in fake.calls if c and c[0] == tool]
    assert len(matches) == 1, f"expected exactly one {tool} call, got {matches}"
    return matches[0]


# --- Command construction ---------------------------------------------------


def test_denoising_issues_dwidenoise_with_input_and_output(tmp_path):
    state = _make_state(tmp_path)
    fake = FakeToolRunner()
    runner = _runner(state, fake)

    assert runner.run_denoising() is True

    call = _find_call(fake, "dwidenoise")
    assert state.dwi_path in call
    assert state.denoised_dwi_path in call


def test_preprocessing_argv_has_pe_dir_and_rpe_pair(tmp_path):
    # User story 1: a given state must drive dwifslpreproc with -pe_dir AP and
    # an -rpe_pair reverse-PE configuration.
    state = _make_state(
        tmp_path,
        pe_direction="AP",
        rpe_scheme="pair",
        reverse_pe_path="/in/reverse_pe.nii.gz",
    )
    fake = FakeToolRunner()
    runner = _runner(state, fake)

    assert runner.run_preprocessing() is True

    call = _find_call(fake, "dwifslpreproc")
    assert "-pe_dir" in call
    assert call[call.index("-pe_dir") + 1] == "AP"
    assert "-rpe_pair" in call
    assert "-se_epi" in call
    assert "/in/reverse_pe.nii.gz" in call


def _write_nifti(path, shape) -> str:
    import nibabel as nib
    import numpy as np

    nib.save(nib.Nifti1Image(np.ones(shape, dtype=np.float32), np.eye(4)), str(path))
    return str(path)


def test_single_reverse_pe_volume_is_paired_before_dwifslpreproc(tmp_path):
    # A lone reversed b=0 (the BIDS dir-PA case) is not what -rpe_pair accepts:
    # the pipeline must hand topup a two-volume pair it built itself.
    bvals = tmp_path / "dwi.bval"
    bvals.write_text("0 1000 1000\n")
    state = _make_state(
        tmp_path,
        dwi_path=_write_nifti(tmp_path / "dwi.nii.gz", (4, 4, 3, 3)),
        bvals_path=str(bvals),
        rpe_scheme="pair",
        reverse_pe_path=_write_nifti(tmp_path / "pa.nii.gz", (4, 4, 3)),
        run_denoising=False,
        run_degibbs=False,
    )
    fake = FakeToolRunner()

    assert _runner(state, fake).run_preprocessing() is True

    import nibabel as nib

    call = _find_call(fake, "dwifslpreproc")
    se_epi = call[call.index("-se_epi") + 1]
    assert se_epi == state.get_output_path("b0_pair.nii.gz")
    assert nib.load(se_epi).shape == (4, 4, 3, 2)


def test_supplied_pair_is_passed_through_unchanged(tmp_path):
    pair = _write_nifti(tmp_path / "b0_pair_in.nii.gz", (4, 4, 3, 2))
    state = _make_state(tmp_path, rpe_scheme="pair", reverse_pe_path=pair)
    fake = FakeToolRunner()

    assert _runner(state, fake).run_preprocessing() is True

    call = _find_call(fake, "dwifslpreproc")
    assert call[call.index("-se_epi") + 1] == pair


def test_unpairable_reverse_pe_fails_the_stage_without_running_the_tool(tmp_path):
    bvals = tmp_path / "dwi.bval"
    bvals.write_text("0 1000 1000\n")
    state = _make_state(
        tmp_path,
        dwi_path=_write_nifti(tmp_path / "dwi.nii.gz", (4, 4, 3, 3)),
        bvals_path=str(bvals),
        rpe_scheme="pair",
        reverse_pe_path=_write_nifti(tmp_path / "pa.nii.gz", (8, 8, 3)),
        run_denoising=False,
        run_degibbs=False,
    )
    fake = FakeToolRunner()
    runner = _runner(state, fake)

    assert runner.run_preprocessing() is False
    assert not [c for c in fake.calls if c and c[0] == "dwifslpreproc"]
    assert any("voxel grid" in line for line in runner.logs)


def test_phase_encode_direction_changes_argv(tmp_path):
    # User story 2: AP vs PA must change the argv the pipeline issues.
    def pe_value(direction):
        state = _make_state(tmp_path, pe_direction=direction, rpe_scheme="none")
        fake = FakeToolRunner()
        assert _runner(state, fake).run_preprocessing() is True
        call = _find_call(fake, "dwifslpreproc")
        return call[call.index("-pe_dir") + 1]

    assert pe_value("AP") == "AP"
    assert pe_value("PA") == "PA"
    assert pe_value("AP") != pe_value("PA")


# --- Control flow -----------------------------------------------------------


def test_nonzero_exit_aborts_denoise(tmp_path):
    # User story 3: inject a non-zero exit at denoising; the stage must fail.
    state = _make_state(tmp_path)
    fake = FakeToolRunner().on(lambda c: c[0] == "dwidenoise", returncode=1)
    runner = _runner(state, fake)

    assert runner.run_denoising() is False
    assert any("exit code 1" in m for m in runner.logs)


def test_missing_binary_reports_failure(tmp_path):
    # User story 4: a "binary not found" outcome must be reported cleanly.
    state = _make_state(tmp_path)
    fake = FakeToolRunner().on(
        lambda c: c[0] == "dwidenoise",
        returncode=127,
        lines=["Command not found: dwidenoise"],
    )
    runner = _runner(state, fake)

    assert runner.run_denoising() is False
    assert any("Command not found: dwidenoise" in m for m in runner.logs)


def test_user_cancel_mid_stage_reports_cancelled(tmp_path):
    # User story 5: a user cancel must make the stage report as cancelled, using
    # the caller's own flag (not a special result field) to disambiguate.
    state = _make_state(tmp_path)
    fake = FakeToolRunner().on(lambda c: True, cancel=True)
    runner = _runner(state, fake)
    runner.cancelled = True  # as if the user clicked cancel during the stage

    assert runner.run_denoising() is False
    assert any("cancelled" in m.lower() for m in runner.logs)


def test_streamed_lines_reach_log_callback(tmp_path):
    # User story 9: the fake drives the streaming callback; the stage's log
    # handling must surface those lines.
    state = _make_state(tmp_path)
    fake = FakeToolRunner().on(
        lambda c: c[0] == "dwidenoise", lines=["denoise 10%", "denoise 100%"]
    )
    runner = _runner(state, fake)

    assert runner.run_denoising() is True
    assert "denoise 10%" in runner.logs
    assert "denoise 100%" in runner.logs


def test_single_fake_captures_every_pipeline_issued_command(tmp_path):
    # User stories 6/7 (scoped to pipeline-issued commands): one injection point
    # records the argv of every stage the pipeline drives directly.
    state = _make_state(tmp_path, alps_method="ALPS-LAB")  # one tensor2metric pass
    fake = FakeToolRunner()
    runner = _runner(state, fake)

    assert runner.run_denoising() is True
    assert runner.run_degibbs() is True
    assert runner.run_preprocessing() is True
    assert runner.run_dti_fitting() is True

    issued = {c[0] for c in fake.calls}
    assert {"dwidenoise", "mrdegibbs", "dwifslpreproc", "dwi2tensor", "tensor2metric"} <= issued


def test_failure_scripted_by_predicate_not_position(tmp_path):
    # User story 8: script the failure by what the command is, not its index in
    # the chain. DTI fitting issues dwi2tensor then tensor2metric; failing the
    # FA-extraction command by predicate must abort the stage.
    state = _make_state(tmp_path, alps_method="ALPS-LAB")
    fake = FakeToolRunner().on(lambda c: "-fa" in c, returncode=1)
    runner = _runner(state, fake)

    assert runner.run_dti_fitting() is False
    # dwi2tensor ran and succeeded; tensor2metric was reached and failed.
    assert [c[0] for c in fake.calls] == ["dwi2tensor", "tensor2metric"]


# --- Registration seam (closes deviation #2 for fsl) ------------------------


def test_run_registration_forwards_runner_to_backend(tmp_path, monkeypatch):
    # Deviation #2 closure (fsl): the single fake injected at the pipeline must
    # reach the registration backend, so the backend's FSL commands cross the
    # same seam. We assert the pipeline forwards *its own* runner into the
    # FSLRegistration constructor -- the seam-crossing call. (run_registration
    # then fails at the real check_available() gate because no FSL is installed;
    # that is expected and not what this test is about. The backend actually
    # routing FSL commands through that runner is covered in
    # tests/test_registration_seam.py.)
    state = _make_state(tmp_path)
    fake = FakeToolRunner()
    pipeline = _runner(state, fake)

    captured: dict[str, object] = {}
    real_cls = registration.FSLRegistration

    def spy(runner=None):
        captured["runner"] = runner
        return real_cls(runner=runner)

    monkeypatch.setattr(registration, "FSLRegistration", spy)

    pipeline.run_registration()

    assert captured["runner"] is fake


# --- dwifslpreproc scratch directory -------------------------------------------


def test_dwifslpreproc_scratch_goes_to_the_subject_output_dir(tmp_path):
    # Left to itself dwifslpreproc makes its scratch directory in the cwd, i.e.
    # wherever the app was launched from.
    state = _make_state(tmp_path, rpe_scheme="none")
    fake = FakeToolRunner()

    assert _runner(state, fake).run_preprocessing() is True

    call = _find_call(fake, "dwifslpreproc")
    assert call[call.index("-scratch") + 1] == state.output_dir


def test_explicit_scratch_option_is_not_overridden(tmp_path):
    state = _make_state(
        tmp_path, rpe_scheme="none", dwifslpreproc_options={"-scratch": "/fast/scratch"}
    )
    fake = FakeToolRunner()

    assert _runner(state, fake).run_preprocessing() is True

    call = _find_call(fake, "dwifslpreproc")
    assert call.count("-scratch") == 1
    assert call[call.index("-scratch") + 1] == "/fast/scratch"


def _failing_preprocessing(tmp_path, **state_overrides):
    """Run a failing dwifslpreproc that leaves a scratch directory behind."""
    state = _make_state(tmp_path, rpe_scheme="none", **state_overrides)
    leftover = tmp_path / "dwifslpreproc-tmp-AB12CD"
    leftover.mkdir()
    (leftover / "eddy_in.nii").write_bytes(b"big")
    fake = FakeToolRunner().on(lambda cmd: cmd[0] == "dwifslpreproc", returncode=1)

    assert _runner(state, fake).run_preprocessing() is False
    return leftover


def test_failed_preprocessing_removes_its_scratch_directory(tmp_path):
    assert not _failing_preprocessing(tmp_path).exists()


def test_nocleanup_keeps_the_scratch_directory_after_a_failure(tmp_path):
    leftover = _failing_preprocessing(tmp_path, dwifslpreproc_options={"-nocleanup": True})
    assert leftover.exists()
