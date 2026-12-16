"""
Command snapshots: the tool commands a run issues, compared with a recording.

For each of four protocols the tool-issuing stages are driven in run order over
the recording fake, and every argv that crossed the ToolRunner seam is compared
with a committed recording in ``tests/command_snapshots/``. No tool executes, so
this answers one question only: did what we ask the tools to do change?

The fake writes no files, and the stages check for and read what earlier tools
left behind. So the test stands in for the tools' *outputs*, never their
commands: before a stage is driven, the files a real run would have on disk by
then are seeded as small synthetic volumes.

A command changed on purpose is recorded with::

    pytest tests/test_command_snapshot.py --update-command-snapshots

which rewrites the recordings; review the diff like any other change.
"""

import difflib
import json
import os
from collections.abc import Callable
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import dti_alps
from dti_alps.processing.fitted_maps import discover_fitted_inputs, import_fitted_maps
from dti_alps.processing.messages import Log, WorkerMessage
from dti_alps.processing.pipeline import PipelineRunner, PipelineState
from tests.conftest import UPDATE_COMMAND_SNAPSHOTS
from tests.fakes import FakeToolRunner

SNAPSHOT_DIR = Path(__file__).parent / "command_snapshots"
TEMPLATES_DIR = Path(dti_alps.__file__).parent / "templates"

SUBJECT = "sub-01"
GRID = (8, 8, 8)
BVALS = "0 1000 1000\n"
BVECS = "0 1 0\n0 0 1\n0 0 0\n"

FSL_TOOLS = ("flirt", "fnirt", "invwarp", "applywarp", "fslmaths")
# What the engine looks up on PATH: the brain-mask tool, and a CPU eddy build.
PATH_TOOLS = ("dwi2mask", "eddy_cpu")


# --- Seeding ----------------------------------------------------------------


def save_image(path, data) -> str:
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), np.eye(4)), str(path))
    return str(path)


def save_dwi(path) -> str:
    """A three-volume series, to go with BVALS and BVECS."""
    return save_image(path, np.ones((*GRID, 3)))


def blob() -> np.ndarray:
    """A volume with a solid cube at its centre: an FA map, or a transformed template."""
    data = np.zeros(GRID)
    data[3:5, 3:5, 3:5] = 1.0
    return data


def touch(path) -> None:
    """A file a stage only checks for, and never reads."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).touch()


def seed_fitted_maps(prefix) -> None:
    """The maps DTI fitting leaves, as far as registration and placement read them."""
    save_image(f"{prefix}_FA.nii.gz", blob())
    vectors = np.zeros((*GRID, 3))
    vectors[..., 2] = 1.0
    for name in ("V1", "V2", "V3"):
        save_image(f"{prefix}_{name}.nii.gz", vectors)
    for name in ("L2", "L3"):
        save_image(f"{prefix}_{name}.nii.gz", np.ones(GRID))
    save_image(f"{prefix}_tensor.nii.gz", np.ones((*GRID, 6)))


def seed_registration_outputs(state: PipelineState) -> None:
    """What the registration tools leave; the stage checks for each after its command."""
    for path in (
        state.brain_mask_path,
        state.fa_brain_path,
        state.affine_mat_path,
        state.warp_coef_path,
        state.inverse_warp_path,
    ):
        touch(path)


@pytest.fixture
def workspace(tmp_path, monkeypatch) -> Path:
    """
    A machine with no tools on it that the engine nonetheless finds complete.

    FSLDIR and PATH point at empty stand-in files, enough for the engine's own
    presence checks; nothing here can execute. The real PATH is replaced, so a
    tool installed on this machine cannot change which commands are issued.
    """
    fsl = tmp_path / "fsl"
    for tool in FSL_TOOLS:
        touch(fsl / "bin" / tool)
    touch(fsl / "data" / "atlases" / "JHU" / "JHU-ICBM-FA-1mm.nii.gz")
    monkeypatch.setenv("FSLDIR", str(fsl))

    path_dir = tmp_path / "path"
    for tool in PATH_TOOLS:
        touch(path_dir / tool)
        (path_dir / tool).chmod(0o755)
    monkeypatch.setenv("PATH", str(path_dir))

    (tmp_path / "input").mkdir()
    return tmp_path


# --- Driving the stages -----------------------------------------------------


class StageDriver:
    """Drives one subject's stages over the recording fake, keeping the log for failures."""

    def __init__(self, workspace: Path, **state_fields) -> None:
        self.fake = FakeToolRunner()
        self.logs: list[str] = []
        output_dir = workspace / "output" / SUBJECT
        output_dir.mkdir(parents=True)
        self.state = PipelineState(
            output_dir=str(output_dir),
            output_prefix=SUBJECT,
            adaptive_roi_placement="Both",
            alps_method="Both",
            **state_fields,
        )
        self.state.setup_output_paths()
        self.pipeline = PipelineRunner(
            self.state,
            progress_callback=self._keep_log,
            runner=self.fake,
        )

    def _keep_log(self, message: WorkerMessage) -> None:
        if isinstance(message, Log):
            self.logs.append(message.text)

    def log_text(self) -> str:
        return "\n".join(self.logs)

    def drive(self, stage: Callable[[], bool]) -> None:
        assert stage() is True, self.log_text()

    def drive_warp_step(self) -> None:
        """
        Drive ROI placement until all four template transforms are recorded.

        Placement skips a transform whose output is already on disk and fails
        on one whose output is not, so no single drive can record all four: a
        seeded output suppresses its command, and a missing one ends the stage.
        Each drive therefore records the next ``applywarp`` and fails; its
        output is seeded and the stage is driven again. The last drive finds
        every transform in place, issues nothing and places the ROIs for real.
        """
        while not self.pipeline.run_roi_placement():
            assert self.fake.calls, self.log_text()
            out = flag_value(self.fake.calls[-1], "--out=")
            assert out and not os.path.exists(out), self.log_text()
            save_image(out, blob())


def flag_value(cmd: list[str], flag: str) -> str | None:
    return next((arg[len(flag) :] for arg in cmd if arg.startswith(flag)), None)


def raw_inputs(workspace: Path) -> dict[str, str]:
    source = workspace / "input"
    (source / "dwi.bval").write_text(BVALS)
    (source / "dwi.bvec").write_text(BVECS)
    return {
        "dwi_path": save_dwi(source / "dwi.nii.gz"),
        "bvecs_path": str(source / "dwi.bvec"),
        "bvals_path": str(source / "dwi.bval"),
    }


def drive_run_from_raw(run: StageDriver) -> None:
    """Every tool-issuing stage of a run from raw DWI, in run order."""
    state, pipeline = run.state, run.pipeline

    run.drive(pipeline.run_denoising)
    save_dwi(state.denoised_dwi_path)

    run.drive(pipeline.run_degibbs)
    save_dwi(state.degibbs_dwi_path)

    if state.use_synb0:
        # eddy writes the corrected series and its rotated gradients; the stage
        # files the gradients under the names the later stages read.
        eddy_out = state.preprocessed_dwi_path.removesuffix(".nii.gz")
        save_dwi(state.preprocessed_dwi_path)
        Path(f"{eddy_out}.eddy_rotated_bvecs").write_text(BVECS)
        run.drive(pipeline.run_eddy_with_synb0)
    else:
        run.drive(pipeline.run_preprocessing)
        save_dwi(state.preprocessed_dwi_path)
        Path(state.get_output_path("bvecs_preproc")).write_text(BVECS)
        Path(state.get_output_path("bvals_preproc")).write_text(BVALS)

    run.drive(pipeline.run_dti_fitting)
    seed_fitted_maps(os.path.join(state.output_dir, SUBJECT))

    seed_registration_outputs(state)
    run.drive(pipeline.run_registration)

    run.drive_warp_step()


def standard_no_reverse_pe(workspace: Path) -> StageDriver:
    run = StageDriver(workspace, **raw_inputs(workspace), rpe_scheme="none")
    drive_run_from_raw(run)
    return run


def standard_reverse_pe_pair(workspace: Path) -> StageDriver:
    # A lone reversed b=0, the usual acquisition: the engine pairs it with the
    # DWI's first b=0 and hands topup the pair it built.
    reverse_pe = save_image(workspace / "input" / "reverse_pe.nii.gz", np.ones(GRID))
    run = StageDriver(
        workspace, **raw_inputs(workspace), rpe_scheme="pair", reverse_pe_path=reverse_pe
    )
    drive_run_from_raw(run)
    return run


def synb0(workspace: Path) -> StageDriver:
    synb0_dir = workspace / "synb0"
    for name in ("topup_fieldcoef.nii.gz", "topup_movpar.txt", "acqparams.txt"):
        touch(synb0_dir / name)
    run = StageDriver(
        workspace, **raw_inputs(workspace), use_synb0=True, synb0_output_dir=str(synb0_dir)
    )
    drive_run_from_raw(run)
    return run


def roi_only_registering(workspace: Path) -> StageDriver:
    """An ROI-only run whose fitted-maps folder has no warp, so it registers."""
    fitted = workspace / "fitted"
    fitted.mkdir()
    seed_fitted_maps(fitted / "scan7")
    save_dwi(fitted / "scan7_dwi_preproc.nii.gz")
    (fitted / "scan7_bvecs_preproc").write_text(BVECS)
    (fitted / "scan7_bvals_preproc").write_text(BVALS)

    inputs = discover_fitted_inputs(str(fitted), "Both").paths
    run = StageDriver(workspace, start_from="fitted", fitted_inputs=inputs)
    # The import is not a stage and issues nothing, but it is what points
    # registration at the folder's preprocessed DWI.
    inspection = import_fitted_maps(run.state, run.logs.append)
    assert not inspection.reuses_warp

    seed_registration_outputs(run.state)
    run.drive(run.pipeline.run_registration)

    run.drive_warp_step()
    return run


PROTOCOLS = {
    "standard_no_reverse_pe": standard_no_reverse_pe,
    "standard_reverse_pe_pair": standard_reverse_pe_pair,
    "synb0": synb0,
    "roi_only_registering": roi_only_registering,
}


# --- Recordings -------------------------------------------------------------


def normalise(calls: list[list[str]], workspace: Path) -> list[list[str]]:
    """Replace the machine-specific path prefixes with placeholders."""
    # Longest first: the stand-in FSLDIR lies inside the temporary directory.
    prefixes = [
        (str(workspace / "fsl"), "<FSLDIR>"),
        (str(TEMPLATES_DIR), "<TEMPLATES>"),
        (str(workspace), "<TMP>"),
    ]

    def placeholder(arg: str) -> str:
        for prefix, name in prefixes:
            arg = arg.replace(prefix, name)
        return arg

    return [[placeholder(arg) for arg in cmd] for cmd in calls]


def command_lines(commands: list[list[str]]) -> list[str]:
    """One argv per line, each a JSON array: exact, and diffable by command."""
    return [json.dumps(cmd) for cmd in commands]


def write_recording(path: Path, commands: list[list[str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    body = ",\n".join(f"  {line}" for line in command_lines(commands))
    path.write_text(f"[\n{body}\n]\n")


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_commands_match_the_recording(protocol, workspace, request):
    run = PROTOCOLS[protocol](workspace)
    issued = normalise(run.fake.calls, workspace)
    recording = SNAPSHOT_DIR / f"{protocol}.json"

    if request.config.getoption(UPDATE_COMMAND_SNAPSHOTS):
        write_recording(recording, issued)
        return

    assert recording.is_file(), (
        f"No recording for {protocol}. Record one with: pytest {UPDATE_COMMAND_SNAPSHOTS}"
    )
    recorded = json.loads(recording.read_text())
    if issued != recorded:
        diff = "\n".join(
            difflib.unified_diff(
                command_lines(recorded),
                command_lines(issued),
                fromfile=f"recorded ({recording.name})",
                tofile="issued now",
                lineterm="",
                n=1,
            )
        )
        pytest.fail(
            f"The commands issued for {protocol} differ from the recording:\n\n{diff}\n\n"
            f"If the change is intended, rewrite the recordings with: "
            f"pytest {UPDATE_COMMAND_SNAPSHOTS}",
            pytrace=False,
        )


def test_recorded_commands_carry_no_machine_specific_path(workspace):
    run = standard_reverse_pe_pair(workspace)

    for cmd in normalise(run.fake.calls, workspace):
        for arg in cmd:
            assert str(workspace) not in arg and str(TEMPLATES_DIR) not in arg
            # Whatever path is left starts at a placeholder, not at a root.
            assert not any(part.startswith("/") for part in arg.split("="))


def test_every_recording_belongs_to_a_protocol():
    assert {p.stem for p in SNAPSHOT_DIR.glob("*.json")} == set(PROTOCOLS)
