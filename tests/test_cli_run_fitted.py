"""
``dti-alps run --fitted``: the ROI-only run from the command line.

The run itself is covered at the batch route in ``tests/test_roi_only_run.py``;
these are the verb's own contract -- flag coherence, refusal before anything is
written, and that the flags reach the engine.
"""

import json

import numpy as np
import pytest

from dti_alps.cli import run as run_verb
from dti_alps.cli.main import EXIT_OK, EXIT_PREFLIGHT, EXIT_USAGE, build_parser
from dti_alps.processing import pipeline
from dti_alps.processing.config_io import write_protocol
from dti_alps.processing.registration.fsl import FSLRegistration
from dti_alps.processing.state import BatchConfig
from tests.test_roi_only_run import (
    GRID,
    SUBJECT,
    RegisteringToolRunner,
    make_fitted_folder,
    save_image,
    snapshot,
)

FSL_TOOLS = {"flirt", "fnirt", "invwarp", "applywarp", "fslmaths"}


def _parse(*argv):
    return build_parser().parse_args(["run", *argv])


@pytest.fixture
def toolchain(monkeypatch, tmp_path):
    """Preflight passes, and every external command goes to a recording fake."""
    monkeypatch.setattr(run_verb, "preflight", lambda *facts: [])
    monkeypatch.setattr(FSLRegistration, "_get_fsl_bin_dir", lambda self: tmp_path / "fslbin")
    monkeypatch.setattr(FSLRegistration, "check_available", lambda self: (True, []))
    monkeypatch.setattr(
        FSLRegistration, "get_template_path", lambda self: tmp_path / "JHU-ICBM-FA-1mm.nii.gz"
    )
    monkeypatch.setattr(pipeline, "SubprocessToolRunner", RegisteringToolRunner)


@pytest.fixture
def path_with(monkeypatch, toolchain):
    """The real preflight, against a PATH holding only the names given."""
    import shutil

    from dti_alps.processing import commands

    def _install(*names):
        monkeypatch.setattr(run_verb, "preflight", commands.preflight)
        monkeypatch.setattr(
            shutil, "which", lambda name: f"/usr/bin/{name}" if name in names else None
        )

    return _install


class TestFlagCoherence:
    def test_fitted_and_subjects_are_mutually_exclusive(self):
        args = _parse("--fitted", "/f", "--subjects", "/d", "--output", "/o")

        assert "mutually exclusive" in run_verb.validate_data_flags(args)

    @pytest.mark.parametrize("flag", ["--dwi", "--bvec", "--bval"])
    def test_fitted_and_the_single_subject_flags_are_mutually_exclusive(self, flag):
        args = _parse("--fitted", "/f", flag, "x", "--output", "/o")

        assert "mutually exclusive" in run_verb.validate_data_flags(args)

    def test_fitted_alone_is_coherent(self):
        assert run_verb.validate_data_flags(_parse("--fitted", "/f", "--output", "/o")) is None

    def test_mutual_exclusion_is_a_usage_error(self, capsys):
        code = run_verb.execute(_parse("--fitted", "/f", "--subjects", "/d", "--output", "/o"))

        assert code == EXIT_USAGE
        assert "mutually exclusive" in capsys.readouterr().err


class TestConfig:
    def test_fitted_sets_the_start_point_and_the_folder(self, tmp_path):
        config = run_verb.build_config(_parse("--fitted", str(tmp_path), "--output", "/o"))

        assert config.start_from == "fitted"
        assert config.fitted_dir == str(tmp_path)

    def test_without_fitted_the_run_starts_from_raw(self):
        config = run_verb.build_config(_parse("--subjects", "/d", "--output", "/o"))

        assert (config.start_from, config.fitted_dir) == ("raw", None)

    def test_an_roi_only_protocol_needs_the_fitted_flag(self, tmp_path, capsys):
        protocol = tmp_path / "protocol.json"
        write_protocol(protocol, BatchConfig(start_from="fitted"))

        code = run_verb.execute(
            _parse("--subjects", "/d", "--output", "/o", "--config", str(protocol))
        )

        assert code == EXIT_USAGE
        assert "--fitted" in capsys.readouterr().err

    def test_subject_id_follows_the_id_depth_rule(self, tmp_path):
        folder = make_fitted_folder(tmp_path)

        shallow = run_verb.resolve_subjects(_parse("--fitted", str(folder), "--output", "/o"))
        deep = run_verb.resolve_subjects(
            _parse("--fitted", str(folder), "--output", "/o", "--id-depth", "2")
        )

        assert [s.subject_id for s in shallow] == ["sub-01"]
        assert [s.subject_id for s in deep] == ["fitted_sub-01"]


class TestRefusal:
    def test_a_missing_file_is_an_error_and_writes_nothing(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        (folder / "scan7_tensor.nii.gz").unlink()
        output = tmp_path / "out"

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        assert code == EXIT_USAGE
        assert "*_tensor.nii.gz" in capsys.readouterr().err
        assert not output.exists()

    def test_an_ambiguous_file_is_an_error_and_writes_nothing(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        (folder / "other_FA.nii.gz").write_bytes(b"")
        output = tmp_path / "out"

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        assert code == EXIT_USAGE
        assert "other_FA.nii.gz" in capsys.readouterr().err
        assert not output.exists()

    @pytest.mark.parametrize(
        "name, shape, said",
        [
            ("scan7_V1.nii.gz", (10, 10, 6, 3), "grid"),
            ("scan7_tensor.nii.gz", (*GRID, 3), "6 volumes"),
            ("scan7_V1.nii.gz", (*GRID, 6), "3 volumes"),
        ],
    )
    def test_a_malformed_map_is_an_error_and_writes_nothing(
        self, tmp_path, toolchain, capsys, name, shape, said
    ):
        folder = make_fitted_folder(tmp_path)
        save_image(folder / name, np.zeros(shape))
        output = tmp_path / "out"

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        err = capsys.readouterr().err
        assert code == EXIT_USAGE
        assert name in err and said in err
        assert not output.exists()

    def test_output_that_is_the_fitted_folders_parent(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        before = snapshot(folder.parent)

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(folder.parent)))

        assert code == EXIT_USAGE
        assert "output directory" in capsys.readouterr().err
        assert snapshot(folder.parent) == before


class TestRun:
    def test_writes_a_results_folder(self, tmp_path, toolchain):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(output), "--method", "ALPS-LAB")
        )

        assert code == EXIT_OK
        assert (output / "alps_results.csv").is_file()
        marker = json.loads((output / SUBJECT / "alps_result.json").read_text())
        assert marker["status"] == "completed"
        assert "fitted" not in json.dumps(marker)

    def test_the_run_log_records_the_fitted_maps_folder(self, tmp_path, toolchain):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        (log,) = output.glob("dti_alps_*.log")
        text = log.read_text()
        assert f"Importing fitted maps from {folder}" in text
        assert "Reusing the imported registration warp" in text

    def test_resume_skips_a_completed_roi_only_run(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        argv = ("--fitted", str(folder), "--output", str(tmp_path / "out"))
        run_verb.execute(_parse(*argv))
        capsys.readouterr()

        code = run_verb.execute(_parse(*argv, "--resume"))

        assert code == EXIT_OK
        assert "Nothing to do" in capsys.readouterr().out

    def test_dry_run_reports_the_folder_and_writes_nothing(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(output), "--dry-run")
        )

        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert str(folder) in out
        assert "reusing existing warp" in out
        assert not output.exists()


class TestWithoutAWarp:
    def test_registers_and_writes_a_results_folder(self, tmp_path, toolchain):
        folder = make_fitted_folder(tmp_path, warp=False)
        output = tmp_path / "out"
        before = snapshot(folder)

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        assert code == EXIT_OK
        marker = json.loads((output / SUBJECT / "alps_result.json").read_text())
        assert marker["status"] == "completed"
        assert (
            output / SUBJECT / "registration" / f"{SUBJECT}_jhu2subject_warp_coef.nii.gz"
        ).is_file()
        assert not list(output.rglob("*dwi_preproc*"))
        assert snapshot(folder) == before

    def test_dry_run_says_registration_will_run(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path, warp=False)
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(output), "--dry-run")
        )

        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "reusing existing warp" not in out
        assert "registration: will run" in out
        assert "scan7_dwi_preproc.nii.gz" in out
        assert not output.exists()

    def test_neither_a_warp_nor_the_dwi_is_an_error_and_writes_nothing(
        self, tmp_path, toolchain, capsys
    ):
        folder = make_fitted_folder(tmp_path, warp=False)
        for path in folder.glob("scan7_*_preproc*"):
            path.unlink()
        output = tmp_path / "out"

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        err = capsys.readouterr().err
        assert code == EXIT_USAGE
        for pattern in ("*_dwi_preproc.nii.gz", "*_bvecs_preproc", "*_bvals_preproc"):
            assert pattern in err
        assert not output.exists()


class TestPreflight:
    @pytest.mark.parametrize("warp", [True, False])
    def test_the_verb_passes_the_start_point_and_the_warp_reuse(
        self, tmp_path, toolchain, monkeypatch, warp
    ):
        asked = []
        monkeypatch.setattr(run_verb, "preflight", lambda *facts: asked.append(facts) or [])
        folder = make_fitted_folder(tmp_path, warp=warp)

        run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(tmp_path / "out"), "--dry-run")
        )

        assert asked == [(False, "fitted", warp)]

    def test_reusing_a_warp_succeeds_with_fsl_and_no_mrtrix(self, tmp_path, path_with):
        path_with(*FSL_TOOLS)
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        assert code == EXIT_OK
        assert (output / "alps_results.csv").is_file()

    def test_without_a_warp_a_missing_dwi2mask_stops_the_run(self, tmp_path, path_with, capsys):
        path_with(*FSL_TOOLS)
        folder = make_fitted_folder(tmp_path, warp=False)
        output = tmp_path / "out"

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        assert code == EXIT_PREFLIGHT
        assert "dwi2mask" in capsys.readouterr().err
        assert not output.exists()

    def test_without_a_warp_dwi2mask_is_the_only_mrtrix_tool_needed(self, tmp_path, path_with):
        path_with(*FSL_TOOLS, "dwi2mask")
        folder = make_fitted_folder(tmp_path, warp=False)

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(tmp_path / "out")))

        assert code == EXIT_OK
