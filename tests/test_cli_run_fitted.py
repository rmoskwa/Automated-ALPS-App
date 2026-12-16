"""
``dti-alps run --fitted``: the ROI-only run from the command line.

The run itself is covered at the batch route in ``tests/test_roi_only_run.py``;
these are the verb's own contract -- flag coherence, refusal before anything is
written, and that the flags reach the engine.
"""

import json

import nibabel as nib
import numpy as np
import pytest

from dti_alps.cli import run as run_verb
from dti_alps.cli.main import (
    EXIT_FAILURES,
    EXIT_OK,
    EXIT_PREFLIGHT,
    EXIT_USAGE,
    build_parser,
    main,
)
from dti_alps.processing import pipeline
from dti_alps.processing.config_io import write_protocol
from dti_alps.processing.registration.fsl import FSLRegistration
from dti_alps.processing.state import BatchConfig
from tests.test_roi_only_run import (
    FSL_ORDER,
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


def _saved(path, data) -> str:
    """Write ``data`` as an image at ``path`` and return the path."""
    save_image(path, data)
    return str(path)


def _elsewhere(tmp_path):
    """A directory outside both the fitted-maps folder and the output directory."""
    folder = tmp_path / "elsewhere"
    folder.mkdir(exist_ok=True)
    return folder


def _stages_line(out):
    """The one dry-run line that lists the stages, whitespace-normalised."""
    (line,) = [line for line in out.splitlines() if line.strip().startswith("stages:")]
    return " ".join(line.split())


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


class TestFlagsWithNoEffect:
    """A flag for a stage an ROI-only run never reaches is refused, not ignored."""

    @pytest.mark.parametrize(
        "flag, value",
        [
            ("--pe-dir", ["AP"]),
            ("--readout", ["0.05"]),
            ("--readout", ["0"]),
            ("--rpe-scheme", ["pair"]),
            ("--rpe", ["/d/rpe.nii.gz"]),
            ("--synb0-dir", ["/d/synb0"]),
            ("--no-denoise", []),
            ("--no-degibbs", []),
            ("--staging", []),
            ("--staging-dir", ["/scratch"]),
            ("--json", ["/d/dwi.json"]),
            ("--nthreads", ["4"]),
        ],
    )
    def test_the_flag_is_a_usage_error_that_names_it(
        self, tmp_path, toolchain, capsys, flag, value
    ):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(output), flag, *value)
        )

        err = capsys.readouterr().err
        assert code == EXIT_USAGE
        # Named as the offender, not merely present because "--fitted" is.
        assert flag in err.replace("--fitted", "")
        assert not output.exists()

    @pytest.mark.parametrize(
        "stage",
        ["dwidenoise", "mrdegibbs", "dwifslpreproc", "synb0_eddy", "dwi2tensor", "tensor2metric"],
    )
    def test_an_option_for_a_stage_that_never_runs_is_a_usage_error(self, capsys, stage):
        code = run_verb.execute(
            _parse("--fitted", "/f", "--output", "/o", "--opt", f"{stage}:-x=1")
        )

        assert code == EXIT_USAGE
        assert f"--opt {stage}:-x" in capsys.readouterr().err

    @pytest.mark.parametrize("stage", ["flirt", "fnirt"])
    def test_a_registration_option_is_accepted(self, stage):
        args = _parse("--fitted", "/f", "--output", "/o", "--opt", f"{stage}:-x=1")

        assert run_verb.validate_data_flags(args) is None

    def test_several_are_all_named(self, capsys):
        code = run_verb.execute(
            _parse("--fitted", "/f", "--output", "/o", "--no-denoise", "--staging")
        )

        err = capsys.readouterr().err
        assert code == EXIT_USAGE
        assert "--no-denoise" in err and "--staging" in err

    def test_the_same_flags_are_accepted_without_fitted(self):
        args = _parse("--subjects", "/d", "--output", "/o", "--no-denoise", "--pe-dir", "AP")

        assert run_verb.validate_data_flags(args) is None


class TestOverrideFlags:
    """``--fitted-pattern`` and ``--fitted-file``: the usage errors (issue #68)."""

    def _error(self, capsys, *argv):
        code = run_verb.execute(_parse("--output", "/o", *argv))
        return code, capsys.readouterr().err

    @pytest.mark.parametrize("flag", ["--fitted-pattern", "--fitted-file"])
    def test_either_flag_without_fitted_is_a_usage_error(self, capsys, flag):
        code, err = self._error(capsys, "--subjects", "/data", flag, "FA=x.nii.gz")

        assert code == EXIT_USAGE
        assert err.startswith("ERROR:") and flag in err and "--fitted" in err

    @pytest.mark.parametrize("flag", ["--fitted-pattern", "--fitted-file"])
    def test_an_unknown_role_is_a_usage_error_that_names_it(self, capsys, flag):
        code, err = self._error(capsys, "--fitted", "/maps", flag, "MD=x.nii.gz")

        assert code == EXIT_USAGE
        assert err.startswith("ERROR:") and flag in err and "MD" in err

    @pytest.mark.parametrize("flag", ["--fitted-pattern", "--fitted-file"])
    @pytest.mark.parametrize("value", ["FA", "=x.nii.gz", "FA="])
    def test_a_malformed_value_is_a_usage_error(self, capsys, flag, value):
        code, err = self._error(capsys, "--fitted", "/maps", flag, value)

        assert code == EXIT_USAGE
        assert err.startswith("ERROR:") and flag in err and "ROLE=" in err

    @pytest.mark.parametrize("flag", ["--fitted-pattern", "--fitted-file"])
    def test_a_role_given_twice_to_one_flag_is_a_usage_error(self, capsys, flag):
        code, err = self._error(capsys, "--fitted", "/maps", flag, "FA=a", flag, "FA=b")

        assert code == EXIT_USAGE
        assert err.startswith("ERROR:") and flag in err and "FA" in err and "more than once" in err

    def test_a_role_may_be_given_to_both_flags(self):
        args = _parse(
            "--fitted", "/maps", "--output", "/o",
            "--fitted-pattern", "FA=*_fa.nii.gz", "--fitted-file", "FA=/e/fa.nii.gz",
        )  # fmt: skip

        assert run_verb.validate_data_flags(args) is None

    def test_a_value_may_hold_a_slash_and_an_equals_sign(self):
        args = _parse(
            "--fitted", "/maps", "--output", "/o", "--fitted-pattern", "warp=reg/*a=b_warp.nii.gz"
        )

        assert run_verb.validate_data_flags(args) is None
        assert run_verb.fitted_overrides(args).patterns == {"warp": "reg/*a=b_warp.nii.gz"}


class TestTensorOrderFlag:
    """``--tensor-order``: the order the fitted tensor was written in."""

    def _fsl_folder(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        tensor = folder / "scan7_tensor.nii.gz"
        save_image(tensor, nib.load(tensor).get_fdata()[..., FSL_ORDER])
        return folder

    def _protocol(self, tmp_path, tensor_order):
        protocol = tmp_path / "protocol.json"
        write_protocol(protocol, BatchConfig(start_from="fitted", tensor_order=tensor_order))
        return str(protocol)

    def test_without_fitted_it_is_a_usage_error(self, capsys):
        code = run_verb.execute(
            _parse("--subjects", "/data", "--output", "/o", "--tensor-order", "fsl")
        )

        err = capsys.readouterr().err
        assert code == EXIT_USAGE
        assert err.startswith("ERROR:") and "--tensor-order" in err and "--fitted" in err

    def test_an_unknown_order_is_refused_by_the_grammar(self, capsys):
        with pytest.raises(SystemExit) as exit_info:
            _parse("--fitted", "/f", "--output", "/o", "--tensor-order", "dtifit")

        assert exit_info.value.code == EXIT_USAGE
        assert "--tensor-order" in capsys.readouterr().err

    def test_the_default_is_mrtrix(self, tmp_path):
        config = run_verb.build_config(_parse("--fitted", str(tmp_path), "--output", "/o"))

        assert config.tensor_order == "mrtrix"

    def test_the_flag_reaches_the_batch_configuration(self, tmp_path):
        args = _parse("--fitted", str(tmp_path), "--output", "/o", "--tensor-order", "fsl")

        assert run_verb.build_config(args).tensor_order == "fsl"

    def test_without_the_flag_the_protocol_governs(self, tmp_path):
        args = _parse(
            "--fitted", str(tmp_path), "--output", "/o",
            "--config", self._protocol(tmp_path, "fsl"),
        )  # fmt: skip

        assert run_verb.build_config(args).tensor_order == "fsl"

    def test_the_flag_wins_over_the_protocol(self, tmp_path):
        args = _parse(
            "--fitted", str(tmp_path), "--output", "/o",
            "--config", self._protocol(tmp_path, "fsl"),
            "--tensor-order", "mrtrix",
        )  # fmt: skip

        assert run_verb.build_config(args).tensor_order == "mrtrix"

    def test_an_fsl_tensor_runs_with_the_fsl_order(self, tmp_path, toolchain):
        folder = self._fsl_folder(tmp_path)
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(output), "--tensor-order", "fsl")
        )

        assert code == EXIT_OK
        marker = json.loads((output / SUBJECT / "alps_result.json").read_text())
        assert marker["status"] == "completed"

    def test_an_fsl_tensor_fails_without_the_flag(self, tmp_path, toolchain):
        folder = self._fsl_folder(tmp_path)
        output = tmp_path / "out"

        code = run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        assert code == EXIT_FAILURES
        (log,) = output.glob("dti_alps_*.log")
        assert "choose FSL tensor order" in log.read_text()

    @pytest.mark.parametrize(
        "argv, line",
        [
            ((), "tensor order: MRtrix"),
            (
                ("--tensor-order", "fsl"),
                "tensor order: FSL (rewritten into MRtrix order on import)",
            ),
        ],
    )
    def test_dry_run_names_the_order(self, tmp_path, toolchain, capsys, argv, line):
        folder = make_fitted_folder(tmp_path)

        run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(tmp_path / "out"), "--dry-run", *argv)
        )

        assert line in capsys.readouterr().out


class TestConfig:
    def test_fitted_sets_the_start_point_and_the_subject_carries_the_fitted_inputs(self, tmp_path):
        folder = make_fitted_folder(tmp_path)
        args = _parse("--fitted", str(folder), "--output", "/o", "--method", "ALPS-LAB")

        config = run_verb.build_config(args)
        discovery = run_verb.resolve_fitted_inputs(args, config).discovery
        (subject,) = run_verb.resolve_subjects(args, discovery.paths)

        assert config.start_from == "fitted"
        assert subject.fitted_inputs == {
            "FA": str(folder / "scan7_FA.nii.gz"),
            "tensor": str(folder / "scan7_tensor.nii.gz"),
            "V1": str(folder / "scan7_V1.nii.gz"),
            "warp": str(folder / "registration" / "scan7_jhu2subject_warp_coef.nii.gz"),
            "brain_mask": str(folder / "registration" / "scan7_brain_mask.nii.gz"),
        }

    def test_without_fitted_the_run_starts_from_raw(self):
        config = run_verb.build_config(_parse("--subjects", "/d", "--output", "/o"))

        assert config.start_from == "raw"

    def test_an_roi_only_protocol_needs_the_fitted_flag(self, tmp_path, capsys):
        protocol = tmp_path / "protocol.json"
        write_protocol(protocol, BatchConfig(start_from="fitted"))

        code = run_verb.execute(
            _parse("--subjects", "/d", "--output", "/o", "--config", str(protocol))
        )

        assert code == EXIT_USAGE
        assert "--fitted" in capsys.readouterr().err

    def test_the_roi_and_alps_flags_reach_the_batch_configuration(self, tmp_path):
        config = run_verb.build_config(
            _parse(
                "--fitted", str(tmp_path), "--output", "/o",
                "--sphere", "2,3",
                "--square", "4",
                "--roi-method", "Standard",
                "--method", "ALPS-PAS",
                "--fa-threshold", "0.3",
            )
        )  # fmt: skip

        assert config.start_from == "fitted"
        assert config.roi_shapes == [
            {"type": "sphere", "radius": 2},
            {"type": "sphere", "radius": 3},
            {"type": "square", "length": 4},
        ]
        assert config.adaptive_roi_placement == "Standard"
        assert config.alps_method == "ALPS-PAS"
        assert config.fa_threshold == 0.3

    def test_a_protocol_file_configures_an_roi_only_run(self, tmp_path):
        protocol = tmp_path / "protocol.json"
        write_protocol(protocol, BatchConfig(alps_method="ALPS-LAB", fa_threshold=0.35))

        config = run_verb.build_config(
            _parse("--fitted", str(tmp_path), "--output", "/o", "--config", str(protocol))
        )

        assert config.start_from == "fitted"
        assert (config.alps_method, config.fa_threshold) == ("ALPS-LAB", 0.35)

    def test_an_roi_only_protocol_runs_with_the_fitted_flag(self, tmp_path, toolchain):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"
        protocol = tmp_path / "protocol.json"
        write_protocol(protocol, BatchConfig(start_from="fitted", alps_method="ALPS-LAB"))

        code = run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(output), "--config", str(protocol))
        )

        assert code == EXIT_OK
        marker = json.loads((output / SUBJECT / "alps_result.json").read_text())
        assert marker["status"] == "completed"
        # ALPS-LAB needs no eigenvalue maps, so the protocol's method governed the import.
        assert not list((output / SUBJECT).rglob("*_L2.nii.gz"))

    def test_subject_id_follows_the_id_depth_rule(self, tmp_path):
        folder = make_fitted_folder(tmp_path)

        shallow = run_verb.resolve_subjects(_parse("--fitted", str(folder), "--output", "/o"))
        deep = run_verb.resolve_subjects(
            _parse("--fitted", str(folder), "--output", "/o", "--id-depth", "2")
        )

        assert [s.subject_id for s in shallow] == ["sub-01"]
        assert [s.subject_id for s in deep] == ["fitted_sub-01"]

    def test_the_subject_is_named_by_the_fa_maps_directory(self, tmp_path):
        args = _parse("--fitted", str(tmp_path / "anywhere"), "--output", "/o")

        (subject,) = run_verb.resolve_subjects(args, {"FA": "/data/maps/sub-07/dti_FA.nii.gz"})

        assert (subject.subject_id, subject.folder_path) == ("sub-07", "/data/maps/sub-07")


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

    def test_the_run_log_records_every_source_path(self, tmp_path, toolchain):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        run_verb.execute(_parse("--fitted", str(folder), "--output", str(output)))

        (log,) = output.glob("dti_alps_*.log")
        text = log.read_text()
        for name in ("scan7_FA.nii.gz", "scan7_tensor.nii.gz", "scan7_V1.nii.gz"):
            assert str(folder / name) in text
        assert str(folder / "registration" / "scan7_jhu2subject_warp_coef.nii.gz") in text
        assert "Reusing the imported registration warp" in text

    def test_resume_skips_a_completed_roi_only_run(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        argv = ("--fitted", str(folder), "--output", str(tmp_path / "out"))
        run_verb.execute(_parse(*argv))
        capsys.readouterr()

        code = run_verb.execute(_parse(*argv, "--resume"))

        assert code == EXIT_OK
        assert "Nothing to do" in capsys.readouterr().out

    def test_resume_reprocesses_when_the_protocol_changed(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"
        argv = ("--fitted", str(folder), "--output", str(output))
        run_verb.execute(_parse(*argv))
        marker = output / SUBJECT / "alps_result.json"
        first_hash = json.loads(marker.read_text())["protocol_hash"]
        capsys.readouterr()

        code = run_verb.execute(_parse(*argv, "--resume", "--fa-threshold", "0.3"))

        assert code == EXIT_OK
        assert "Nothing to do" not in capsys.readouterr().out
        rewritten = json.loads(marker.read_text())
        assert rewritten["status"] == "completed"
        assert rewritten["protocol_hash"] != first_hash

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

    def test_dry_run_lists_the_stages_when_a_warp_is_reused(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)

        run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(tmp_path / "out"), "--dry-run")
        )

        assert _stages_line(capsys.readouterr().out) == "stages: ROI placement, ALPS calculation"


class TestOverrides:
    """``--fitted-pattern`` and ``--fitted-file`` change what the run reads (issue #68)."""

    def test_a_pattern_finds_a_renamed_map(self, tmp_path, toolchain):
        folder = make_fitted_folder(tmp_path)
        (folder / "scan7_FA.nii.gz").rename(folder / "scan7_fractional.nii.gz")
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse(
                "--fitted",
                str(folder),
                "--output",
                str(output),
                "--fitted-pattern",
                "FA=*_fractional.nii.gz",
            )  # fmt: skip
        )

        assert code == EXIT_OK
        marker = json.loads((output / SUBJECT / "alps_result.json").read_text())
        assert marker["status"] == "completed"

    def test_an_explicit_file_beats_the_one_discovery_found(self, tmp_path, toolchain):
        folder = make_fitted_folder(tmp_path)
        elsewhere = tmp_path / "elsewhere" / "sub-99"
        elsewhere.mkdir(parents=True)
        explicit = _saved(elsewhere / "dti_FA.nii.gz", np.full(GRID, 0.25))
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse(
                "--fitted", str(folder), "--output", str(output), "--fitted-file", f"FA={explicit}"
            )
        )

        assert code == EXIT_OK
        # The subject is named from the FA map's folder, and the FA imported is the explicit one.
        imported = output / "sub-99" / "sub-99_FA.nii.gz"
        assert imported.read_bytes() == (elsewhere / "dti_FA.nii.gz").read_bytes()

    def test_a_relative_explicit_path_is_made_absolute(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        args = _parse("--fitted", "maps", "--output", "/o", "--fitted-file", "FA=x/dti_FA.nii.gz")

        discovery = run_verb.resolve_fitted_inputs(args, run_verb.build_config(args)).discovery

        assert discovery.paths["FA"] == str(tmp_path / "x" / "dti_FA.nii.gz")

    def test_scattered_inputs_run_and_are_only_read(self, tmp_path, toolchain):
        folder = make_fitted_folder(tmp_path)
        tensors, vectors, reg = (tmp_path / "scattered" / n for n in ("tensors", "vectors", "reg"))
        for directory in (tensors, vectors, reg):
            directory.mkdir(parents=True)
        (folder / "scan7_tensor.nii.gz").rename(tensors / "t.nii.gz")
        (folder / "scan7_V1.nii.gz").rename(vectors / "principal.nii.gz")
        (folder / "registration" / "scan7_jhu2subject_warp_coef.nii.gz").rename(reg / "w.nii.gz")
        (folder / "registration" / "scan7_brain_mask.nii.gz").rename(reg / "mask.nii.gz")
        output = tmp_path / "out"
        before = snapshot(tmp_path)

        code = run_verb.execute(
            _parse(
                "--fitted",
                str(folder),
                "--output",
                str(output),
                "--fitted-file",
                f"tensor={tensors / 't.nii.gz'}",
                "--fitted-file",
                f"V1={vectors / 'principal.nii.gz'}",
                "--fitted-file",
                f"warp={reg / 'w.nii.gz'}",
                "--fitted-file",
                f"brain_mask={reg / 'mask.nii.gz'}",
            )  # fmt: skip
        )

        assert code == EXIT_OK
        marker = json.loads((output / SUBJECT / "alps_result.json").read_text())
        assert marker["status"] == "completed"
        after = snapshot(tmp_path)
        assert {name: digest for name, digest in after.items() if name in before} == before
        assert all(name.startswith("out/") for name in set(after) - set(before))

    def test_an_explicit_warp_settles_a_folder_holding_two(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        chosen = _saved(_elsewhere(tmp_path) / "chosen_warp.nii.gz", np.full(GRID, 2.0))
        save_image(folder / "registration" / "other_jhu2subject_warp_coef.nii.gz", np.zeros(GRID))
        output = tmp_path / "out"
        argv = ("--fitted", str(folder), "--output", str(output), "--fitted-file", f"warp={chosen}")

        assert run_verb.execute(_parse(*argv, "--dry-run")) == EXIT_OK
        assert "reusing existing warp" in capsys.readouterr().out
        assert run_verb.execute(_parse(*argv)) == EXIT_OK

        imported = output / SUBJECT / "registration" / f"{SUBJECT}_jhu2subject_warp_coef.nii.gz"
        assert imported.read_bytes() == (tmp_path / "elsewhere" / "chosen_warp.nii.gz").read_bytes()

    def test_two_warps_without_an_override_are_still_refused(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        save_image(folder / "registration" / "other_jhu2subject_warp_coef.nii.gz", np.zeros(GRID))
        explicit = _saved(_elsewhere(tmp_path) / "dti_FA.nii.gz", np.full(GRID, 0.5))
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse(
                "--fitted", str(folder), "--output", str(output), "--fitted-file", f"FA={explicit}"
            )
        )

        err = capsys.readouterr().err
        assert code == EXIT_USAGE
        assert "ambiguous" in err and "other_jhu2subject_warp_coef.nii.gz" in err
        assert not output.exists()

    def test_a_role_missing_under_its_own_pattern_is_refused_by_that_pattern(
        self, tmp_path, toolchain, capsys
    ):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse(
                "--fitted",
                str(folder),
                "--output",
                str(output),
                "--fitted-pattern",
                "tensor=*_dt.nii.gz",
            )  # fmt: skip
        )

        assert code == EXIT_USAGE
        assert "missing: *_dt.nii.gz" in capsys.readouterr().err
        assert not output.exists()

    @pytest.mark.parametrize("role", ["FA", "warp"])
    def test_an_explicit_file_that_is_not_there_is_refused(self, tmp_path, toolchain, capsys, role):
        folder = make_fitted_folder(tmp_path)
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse(
                "--fitted",
                str(folder),
                "--output",
                str(output),
                "--fitted-file",
                f"{role}={tmp_path / 'gone' / 'nothing.nii.gz'}",
            )  # fmt: skip
        )

        assert code == EXIT_USAGE
        assert "nothing.nii.gz" in capsys.readouterr().err
        assert not output.exists()

    def test_output_into_an_explicit_files_folder_is_refused_naming_it(
        self, tmp_path, toolchain, capsys
    ):
        folder = make_fitted_folder(tmp_path)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        tensor = elsewhere / "t.nii.gz"
        (folder / "scan7_tensor.nii.gz").rename(tensor)
        before = snapshot(tmp_path)

        code = run_verb.execute(
            _parse(
                "--fitted",
                str(folder),
                "--output",
                str(elsewhere),
                "--fitted-file",
                f"tensor={tensor}",
            )  # fmt: skip
        )

        err = capsys.readouterr().err
        assert code == EXIT_USAGE
        assert "output directory" in err and f"into {elsewhere}," in err
        assert snapshot(tmp_path) == before

    def test_dry_run_marks_where_each_file_came_from(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path)
        (folder / "scan7_V1.nii.gz").rename(folder / "scan7_principal.nii.gz")
        explicit = _saved(_elsewhere(tmp_path) / "dti_FA.nii.gz", np.full(GRID, 0.5))
        output = tmp_path / "out"

        code = run_verb.execute(
            _parse(
                "--fitted",
                str(folder),
                "--output",
                str(output),
                "--dry-run",
                "--fitted-pattern",
                "V1=*_principal.nii.gz",
                "--fitted-file",
                f"FA={explicit}",
            )  # fmt: skip
        )

        lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
        warp = folder / "registration" / "scan7_jhu2subject_warp_coef.nii.gz"
        assert code == EXIT_OK
        assert f"FA: {explicit} (explicit)" in lines
        assert f"tensor: {folder / 'scan7_tensor.nii.gz'} (pattern *_tensor.nii.gz)" in lines
        assert f"V1: {folder / 'scan7_principal.nii.gz'} (pattern *_principal.nii.gz)" in lines
        assert f"warp: {warp} (pattern registration/*_jhu2subject_warp_coef.nii.gz)" in lines
        assert not output.exists()

    def test_dry_run_without_a_warp_lists_what_registration_reads(
        self, tmp_path, toolchain, capsys
    ):
        folder = make_fitted_folder(tmp_path, warp=False)

        run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(tmp_path / "out"), "--dry-run")
        )

        lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
        dwi = folder / "scan7_dwi_preproc.nii.gz"
        assert f"dwi_preproc: {dwi} (pattern *_dwi_preproc.nii.gz)" in lines
        assert not any(line.startswith("warp:") for line in lines)

    def test_a_protocol_never_carries_the_patterns_or_the_paths(self, tmp_path):
        args = _parse(
            "--fitted", "/maps", "--output", "/o",
            "--fitted-pattern", "FA=*_fractional.nii.gz",
            "--fitted-file", "tensor=/elsewhere/dt.nii.gz",
        )  # fmt: skip
        protocol = tmp_path / "protocol.json"

        write_protocol(protocol, run_verb.build_config(args))

        text = protocol.read_text()
        assert "fractional" not in text and "/elsewhere" not in text and "/maps" not in text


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

    def test_dry_run_lists_registration_among_the_stages(self, tmp_path, toolchain, capsys):
        folder = make_fitted_folder(tmp_path, warp=False)

        run_verb.execute(
            _parse("--fitted", str(folder), "--output", str(tmp_path / "out"), "--dry-run")
        )

        assert (
            _stages_line(capsys.readouterr().out)
            == "stages: registration, ROI placement, ALPS calculation"
        )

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


class TestHelp:
    def test_run_help_documents_the_roi_only_run(self, capsys):
        with pytest.raises(SystemExit) as exit_info:
            main(["run", "--help"])

        text = " ".join(capsys.readouterr().out.split())
        assert exit_info.value.code == 0
        assert "--fitted DIR" in text
        assert "--fitted-pattern ROLE=GLOB" in text and "--fitted-file ROLE=PATH" in text
        assert "FA, tensor, V1, L2, L3, V2, V3, warp, brain_mask, dwi_preproc" in text
        for naming in ("*_FA", "*_tensor", "*_V1", ".nii.gz", "*_jhu2subject_warp_coef"):
            assert naming in text
        assert "MRtrix component order (D11, D22, D33, D12, D13, D23)" in text
        assert "--tensor-order {mrtrix,fsl}" in text
        assert "(Dxx, Dxy, Dxz, Dyy, Dyz, Dzz)" in text
