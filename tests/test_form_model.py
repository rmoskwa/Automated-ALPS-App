"""
Unit tests for the tk-free input/form model (gui/form_model.py).

These build ``FormState`` fixtures and assert the resulting
``BatchState``/``OutputConfig``/``roi_shapes``/CLI-option dicts and
``Readiness`` — no Tkinter or PySide6 object is named and the window is never
instantiated. This suite is the regression net across the eventual Tk->Qt swap,
mirroring ``test_result_model.py`` for the output side.
"""

from dti_alps.gui.form_model import (
    NAV_DATA_INPUT,
    NAV_NONE,
    NAV_OUTPUT_SETUP,
    NAV_ROI,
    NAV_SYNB0,
    Blocker,
    FormState,
    OptionState,
    Readiness,
    RoiShape,
    build_batch_state,
    compute_blockers,
    compute_readiness,
)
from dti_alps.processing.config_io import (
    PROTOCOL_FIELDS,
    protocol_hash,
    read_protocol,
    write_protocol,
)
from dti_alps.processing.constants import (
    ALPS_METHODS,
    DEFAULT_ALPS_METHOD,
    DEFAULT_ROI_METHOD,
    ROI_METHOD_OPTIONS,
    AdaptiveSearchConfig,
)
from dti_alps.processing.discovery import SubjectFiles
from dti_alps.processing.state import BatchConfig, BatchState, OutputConfig, PipelineState
from dti_alps.processing.validators import is_readout_valid


def _valid_subject(subject_id: str = "sub-01") -> SubjectFiles:
    """A subject whose required files are all present (is_valid is True)."""
    return SubjectFiles(
        subject_id=subject_id,
        folder_path=f"/data/{subject_id}",
        dwi_path="dwi.nii.gz",
        bvec_path="dwi.bvec",
        bval_path="dwi.bval",
    )


def _invalid_subject(subject_id: str = "sub-bad") -> SubjectFiles:
    """A subject missing its DWI (is_valid is False)."""
    return SubjectFiles(
        subject_id=subject_id,
        folder_path=f"/data/{subject_id}",
        bvec_path="dwi.bvec",
        bval_path="dwi.bval",
    )


class TestBuildBatchState:
    """build_batch_state() maps a FormState snapshot to a BatchState."""

    def test_fully_populated_form(self):
        """Scalar fields flow through to BatchConfig unchanged."""
        form = FormState(
            run_denoising=False,
            run_degibbs=False,
            pe_direction="PA",
            auto_pe_direction=False,
            readout_auto=False,
            readout_raw="0.062",
            rpe_scheme="all",
            fa_threshold=0.3,
            alps_method="ALPS-LAB",
            adaptive_roi_placement="Standard",
            output_dir="/out",
            staging_enabled=True,
            staging_dir_raw="/scratch",
            roi_shapes=(RoiShape("sphere", 3.0),),
        )
        subjects = [_valid_subject("a"), _valid_subject("b")]

        state = build_batch_state(form, subjects)

        assert isinstance(state, BatchState)
        cfg = state.config
        assert cfg.run_denoising is False
        assert cfg.run_degibbs is False
        assert cfg.pe_direction == "PA"
        assert cfg.auto_pe_direction is False
        assert cfg.readout_time == 0.062
        assert cfg.rpe_scheme == "all"
        assert cfg.fa_threshold == 0.3
        assert cfg.alps_method == "ALPS-LAB"
        assert cfg.adaptive_roi_placement == "Standard"
        assert cfg.output_dir == "/out"
        assert cfg.staging_enabled is True
        assert cfg.staging_dir == "/scratch"
        # subjects are copied, not aliased
        assert state.subjects == subjects
        assert state.subjects is not subjects

    def test_readout_auto_resolves_to_none(self):
        """Auto mode defers readout resolution downstream -> readout_time is None."""
        form = FormState(readout_auto=True, readout_raw="ignored")
        cfg = build_batch_state(form, []).config
        assert cfg.readout_time is None

    def test_readout_manual_unparseable_falls_back_to_default(self):
        """Bad manual input is coerced to the default on the build path (runs)."""
        form = FormState(readout_auto=False, readout_raw="not-a-number")
        cfg = build_batch_state(form, []).config
        assert cfg.readout_time == 0.05

    def test_untouched_form_runs_the_default_2p5mm_sphere(self):
        """The ROI shapes list starts with Sphere 2.5 mm."""
        cfg = build_batch_state(FormState(), []).config
        assert cfg.roi_shapes == [{"type": "sphere", "radius": 2.5}]

    def test_roi_shapes_list_maps_to_geometry_in_list_order(self):
        """Kinds and sizes mix freely; the run processes them in insertion order."""
        form = FormState(
            roi_shapes=(
                RoiShape("square", 6.0),
                RoiShape("sphere", 3.0),
                RoiShape("square", 4.5),
                RoiShape("sphere", 1.5),
            )
        )
        cfg = build_batch_state(form, []).config
        assert cfg.roi_shapes == [
            {"type": "square", "length": 6.0},
            {"type": "sphere", "radius": 3.0},
            {"type": "square", "length": 4.5},
            {"type": "sphere", "radius": 1.5},
        ]

    def test_empty_roi_shapes_list_is_not_silently_defaulted(self):
        """The "nothing selected" fallback is gone: an empty list stays empty."""
        cfg = build_batch_state(FormState(roi_shapes=()), []).config
        assert cfg.roi_shapes == []

    def test_adaptive_search_maps_five_ints_to_envelope(self):
        """The five FormState scalars assemble into BatchConfig.adaptive_search."""
        form = FormState(
            search_x=4,
            search_y=2,
            search_z=1,
            max_pair_y_offset=3,
            max_pair_z_offset=2,
        )
        cfg = build_batch_state(form, []).config
        assert cfg.adaptive_search == AdaptiveSearchConfig(
            search_x=4, search_y=2, search_z=1, max_pair_y_offset=3, max_pair_z_offset=2
        )

    def test_adaptive_search_unset_form_yields_defaults(self):
        """An untouched form reproduces the historical 3 / 1 / 2 / 1 / 1 envelope."""
        cfg = build_batch_state(FormState(), []).config
        assert cfg.adaptive_search == AdaptiveSearchConfig()

    def test_cli_options_rules(self):
        """Disabled skipped, flag->True, value passthrough, int coerced, junk skipped."""
        form = FormState(
            cli_options={
                "dwidenoise": {
                    "-off": OptionState(enabled=False, type="flag"),
                    "-on": OptionState(enabled=True, type="flag"),
                    "-val": OptionState(enabled=True, value="foo", type="value"),
                    "-empty": OptionState(enabled=True, value="", type="value"),
                    "-n": OptionState(enabled=True, value="7", type="int"),
                    "-bad": OptionState(enabled=True, value="x", type="int"),
                }
            }
        )
        opts = build_batch_state(form, []).config.dwidenoise_options
        assert opts == {"-on": True, "-val": "foo", "-n": 7}

    def test_cli_options_collected_per_stage(self):
        """Each of the eight stage keys is collected into its own config dict."""
        form = FormState(
            cli_options={
                "dwidenoise": {"-a": OptionState(enabled=True, type="flag")},
                "mrdegibbs": {"-b": OptionState(enabled=True, type="flag")},
                "dwifslpreproc": {"-c": OptionState(enabled=True, type="flag")},
                "dwi2tensor": {"-d": OptionState(enabled=True, type="flag")},
                "tensor2metric": {"-e": OptionState(enabled=True, type="flag")},
                "flirt": {"-f": OptionState(enabled=True, type="flag")},
                "fnirt": {"-g": OptionState(enabled=True, type="flag")},
                "synb0_eddy": {"-h": OptionState(enabled=True, type="flag")},
            },
            use_synb0=True,
            synb0_output_dir_raw="/synb0",
        )
        cfg = build_batch_state(form, []).config
        assert cfg.dwidenoise_options == {"-a": True}
        assert cfg.mrdegibbs_options == {"-b": True}
        assert cfg.dwifslpreproc_options == {"-c": True}
        assert cfg.dwi2tensor_options == {"-d": True}
        assert cfg.tensor2metric_options == {"-e": True}
        assert cfg.flirt_options == {"-f": True}
        assert cfg.fnirt_options == {"-g": True}
        assert cfg.synb0_eddy_options == {"-h": True}

    def test_missing_cli_stage_yields_empty_dict(self):
        """A stage absent from the snapshot collects to an empty option dict."""
        cfg = build_batch_state(FormState(), []).config
        assert cfg.dwifslpreproc_options == {}

    def test_output_config_reflects_flags_with_default_true(self):
        """Explicit flags win; unspecified keys (incl. never-surfaced ones) stay True."""
        form = FormState(output_flags={"tensor": False, "log_file": False})
        oc = build_batch_state(form, []).config.output_config
        assert isinstance(oc, OutputConfig)
        assert oc.tensor is False
        assert oc.log_file is False
        # unspecified GUI key defaults true
        assert oc.fa_map is True
        # never-surfaced keys keep their OutputConfig defaults
        assert oc.b0_image is True
        assert oc.brain_mask is True

    def test_synb0_dir_empty_becomes_none(self):
        """Blank synB0 dir -> None; eddy options collected regardless of mode."""
        form = FormState(use_synb0=False, synb0_output_dir_raw="")
        cfg = build_batch_state(form, []).config
        assert cfg.synb0_output_dir is None

    def test_synb0_dir_populated_passes_through(self):
        """A non-blank synB0 dir passes through verbatim."""
        form = FormState(use_synb0=True, synb0_output_dir_raw="/data/synb0")
        cfg = build_batch_state(form, []).config
        assert cfg.synb0_output_dir == "/data/synb0"

    def test_staging_dir_empty_becomes_none(self):
        """Blank staging dir -> None."""
        cfg = build_batch_state(FormState(staging_dir_raw=""), []).config
        assert cfg.staging_dir is None


class TestComputeReadiness:
    """compute_readiness() reproduces the Run-button decision as structured flags."""

    def _ready_form(self) -> FormState:
        return FormState(output_dir="/out", readout_auto=True)

    def test_all_conditions_met(self):
        r = compute_readiness(self._ready_form(), [_valid_subject()])
        assert isinstance(r, Readiness)
        assert r.can_run is True
        assert r == Readiness(
            can_run=True,
            has_subjects=True,
            all_subjects_valid=True,
            has_output_dir=True,
            readout_valid=True,
            synb0_dir_valid=True,
        )

    def test_empty_roi_shapes_list_blocks_run(self):
        form = FormState(output_dir="/out", readout_auto=True, roi_shapes=())
        r = compute_readiness(form, [_valid_subject()])
        assert r.can_run is False
        assert r.has_roi_shapes is False

    def test_pair_scheme_without_reverse_pe_blocks(self):
        form = FormState(output_dir="/out", readout_auto=True, rpe_scheme="pair")
        r = compute_readiness(form, [_valid_subject()])
        assert r.can_run is False
        assert r.reverse_pe_available is False

    def test_pair_scheme_with_reverse_pe_runs(self):
        form = FormState(output_dir="/out", readout_auto=True, rpe_scheme="pair")
        subject = _valid_subject()
        subject.reverse_pe_path = "b0_PA.nii.gz"
        assert compute_readiness(form, [subject]).can_run is True

    def test_synb0_route_does_not_need_a_reverse_pe_image(self):
        form = FormState(
            output_dir="/out",
            readout_auto=True,
            rpe_scheme="pair",
            use_synb0=True,
            synb0_output_dir_raw="/synb0",
        )
        assert compute_readiness(form, [_valid_subject()]).can_run is True

    def test_no_subjects_blocks(self):
        r = compute_readiness(self._ready_form(), [])
        assert r.can_run is False
        assert r.has_subjects is False
        assert r.all_subjects_valid is False

    def test_invalid_subject_blocks(self):
        r = compute_readiness(self._ready_form(), [_valid_subject(), _invalid_subject()])
        assert r.can_run is False
        assert r.has_subjects is True
        assert r.all_subjects_valid is False

    def test_missing_output_dir_blocks(self):
        form = FormState(output_dir="", readout_auto=True)
        r = compute_readiness(form, [_valid_subject()])
        assert r.can_run is False
        assert r.has_output_dir is False

    def test_invalid_manual_readout_blocks(self):
        form = FormState(output_dir="/out", readout_auto=False, readout_raw="junk")
        r = compute_readiness(form, [_valid_subject()])
        assert r.can_run is False
        assert r.readout_valid is False

    def test_synb0_mode_requires_dir(self):
        form = FormState(output_dir="/out", use_synb0=True, synb0_output_dir_raw="")
        r = compute_readiness(form, [_valid_subject()])
        assert r.can_run is False
        assert r.synb0_dir_valid is False

    def test_synb0_mode_with_dir_ready(self):
        form = FormState(output_dir="/out", use_synb0=True, synb0_output_dir_raw="/synb0")
        r = compute_readiness(form, [_valid_subject()])
        assert r.can_run is True
        assert r.synb0_dir_valid is True

    def test_non_synb0_mode_ignores_synb0_dir(self):
        """Outside synB0 mode a blank synB0 dir does not block."""
        form = FormState(output_dir="/out", use_synb0=False, synb0_output_dir_raw="")
        r = compute_readiness(form, [_valid_subject()])
        assert r.synb0_dir_valid is True
        assert r.can_run is True

    def test_missing_tools_block_an_otherwise_ready_form(self):
        """A broken PATH disables Run, as it exits 3 on the CLI."""
        r = compute_readiness(self._ready_form(), [_valid_subject()], ["fnirt"])
        assert r.can_run is False
        assert r.tools_available is False
        # The form itself is faultless -- only the environment fails.
        assert r.has_subjects is True
        assert r.has_output_dir is True

    def test_tools_default_to_available(self):
        """Callers that never probe PATH keep today's behaviour."""
        r = compute_readiness(self._ready_form(), [_valid_subject()])
        assert r.tools_available is True


class TestComputeBlockers:
    """compute_blockers() turns unmet conditions into ordered to-do rows."""

    def _ready_form(self) -> FormState:
        return FormState(output_dir="/out", readout_auto=True)

    def test_ready_form_has_no_blockers(self):
        assert compute_blockers(self._ready_form(), [_valid_subject()]) == []

    def test_no_subjects_yields_single_add_row(self):
        """Zero subjects -> the 'add' row only; the validity row is suppressed."""
        blockers = compute_blockers(self._ready_form(), [])
        assert blockers == [Blocker("No subjects added", NAV_DATA_INPUT)]

    def test_some_invalid_subjects_pluralised(self):
        subjects = [_valid_subject(), _invalid_subject("bad-1"), _invalid_subject("bad-2")]
        blockers = compute_blockers(self._ready_form(), subjects)
        assert blockers == [Blocker("2 subjects are invalid", NAV_DATA_INPUT)]

    def test_single_invalid_subject_singular(self):
        blockers = compute_blockers(self._ready_form(), [_valid_subject(), _invalid_subject()])
        assert blockers == [Blocker("1 subject is invalid", NAV_DATA_INPUT)]

    def test_invalid_readout_row(self):
        form = FormState(output_dir="/out", readout_auto=False, readout_raw="junk")
        blockers = compute_blockers(form, [_valid_subject()])
        assert Blocker("Readout time is invalid", NAV_DATA_INPUT) in blockers

    def test_missing_output_dir_row(self):
        form = FormState(output_dir="", readout_auto=True)
        blockers = compute_blockers(form, [_valid_subject()])
        assert blockers == [Blocker("Output folder not set", NAV_OUTPUT_SETUP)]

    def test_empty_roi_shapes_list_names_the_fix(self):
        form = FormState(output_dir="/out", readout_auto=True, roi_shapes=())
        blockers = compute_blockers(form, [_valid_subject()])
        assert blockers == [Blocker("Add at least one ROI shape", NAV_ROI)]

    def test_roi_shapes_blocker_sits_between_synb0_and_output_setup(self):
        form = FormState(use_synb0=True, roi_shapes=())
        assert compute_blockers(form, [_valid_subject()]) == [
            Blocker("synB0 output folder not set", NAV_SYNB0),
            Blocker("Add at least one ROI shape", NAV_ROI),
            Blocker("Output folder not set", NAV_OUTPUT_SETUP),
        ]

    def test_empty_roi_shapes_blockers_agree_with_readiness(self):
        form = FormState(output_dir="/out", readout_auto=True, roi_shapes=())
        subjects = [_valid_subject()]
        assert (compute_blockers(form, subjects) == []) is compute_readiness(form, subjects).can_run

    def test_synb0_dir_row_only_in_synb0_mode(self):
        form = FormState(output_dir="/out", use_synb0=True, synb0_output_dir_raw="")
        blockers = compute_blockers(form, [_valid_subject()])
        assert blockers == [Blocker("synB0 output folder not set", NAV_SYNB0)]

    def test_non_synb0_mode_omits_synb0_row(self):
        form = FormState(output_dir="/out", use_synb0=False, synb0_output_dir_raw="")
        assert compute_blockers(form, [_valid_subject()]) == []

    def test_rows_ordered_by_nav_flow(self):
        """Data Input rows, then synB0, then Output Setup."""
        form = FormState(
            output_dir="",
            readout_auto=False,
            readout_raw="junk",
            use_synb0=True,
            synb0_output_dir_raw="",
        )
        blockers = compute_blockers(form, [])
        assert blockers == [
            Blocker("No subjects added", NAV_DATA_INPUT),
            Blocker("Readout time is invalid", NAV_DATA_INPUT),
            Blocker("synB0 output folder not set", NAV_SYNB0),
            Blocker("Output folder not set", NAV_OUTPUT_SETUP),
        ]

    def test_missing_tools_row_is_last_and_unclickable(self):
        """The environment row sorts after every form row and targets no page."""
        form = FormState(output_dir="", readout_auto=True)
        blockers = compute_blockers(form, [_valid_subject()], ["fnirt"])
        assert blockers == [
            Blocker("Output folder not set", NAV_OUTPUT_SETUP),
            Blocker("Not on PATH: fnirt — install MRtrix3/FSL", NAV_NONE),
        ]

    def test_many_missing_tools_collapse_to_one_row(self):
        """An uninstalled FSL must not fill the strip with eight rows."""
        missing = ["flirt", "fnirt", "invwarp", "applywarp", "fslmaths"]
        blockers = compute_blockers(self._ready_form(), [_valid_subject()], missing)
        assert blockers == [
            Blocker(
                "Not on PATH: flirt, fnirt, invwarp, applywarp, fslmaths — install MRtrix3/FSL",
                NAV_NONE,
            )
        ]

    def test_pair_scheme_without_reverse_pe_names_the_count(self):
        form = FormState(output_dir="/out", readout_auto=True, rpe_scheme="pair")
        with_rpe = _valid_subject("sub-03")
        with_rpe.reverse_pe_path = "b0_PA.nii.gz"
        subjects = [_valid_subject("sub-01"), _valid_subject("sub-02"), with_rpe]
        assert compute_blockers(form, subjects) == [
            Blocker("2 subjects have no reverse PE image (RPE scheme 'pair')", NAV_DATA_INPUT)
        ]

    def test_single_subject_without_reverse_pe_singular(self):
        form = FormState(output_dir="/out", readout_auto=True, rpe_scheme="pair")
        assert compute_blockers(form, [_valid_subject()]) == [
            Blocker("1 subject has no reverse PE image (RPE scheme 'pair')", NAV_DATA_INPUT)
        ]

    def test_blocker_empty_iff_readiness_can_run_for_reverse_pe(self):
        form = FormState(output_dir="/out", readout_auto=True, rpe_scheme="pair")
        subjects = [_valid_subject()]
        assert (compute_blockers(form, subjects) == []) is compute_readiness(form, subjects).can_run

    def test_blocker_empty_iff_readiness_can_run(self):
        """The strip empties exactly when the Run button would enable."""
        form = FormState(output_dir="/out", readout_auto=True)
        subjects = [_valid_subject()]
        assert (compute_blockers(form, subjects) == []) is compute_readiness(form, subjects).can_run

    def test_blocker_empty_iff_readiness_can_run_with_missing_tools(self):
        """The invariant holds for the environment condition too, not just the form."""
        form = FormState(output_dir="/out", readout_auto=True)
        subjects = [_valid_subject()]
        missing = ["fnirt"]
        assert (compute_blockers(form, subjects, missing) == []) is compute_readiness(
            form, subjects, missing
        ).can_run


class TestReadoutValidityInversionGuard:
    """
    Guard against the Decision-4 inversion: the button check must NOT be the
    coerce-to-default resolver. Auto mode is always valid; unparseable manual
    input is invalid (where resolve_readout_time would return its default).
    """

    def test_auto_mode_always_valid(self):
        assert is_readout_valid(True, "") is True
        assert is_readout_valid(True, "garbage") is True

    def test_manual_unparseable_is_invalid(self):
        assert is_readout_valid(False, "garbage") is False

    def test_manual_parseable_is_valid(self):
        assert is_readout_valid(False, "0.05") is True


class TestRoiAndAlpsMethodDefaultsAgree:
    """
    The ROI/ALPS method vocabularies and defaults live in the engine, so the
    three consumers cannot disagree about them.

    The divergence this guards against was real: ``BatchConfig`` and
    ``PipelineState`` defaulted ``adaptive_roi_placement`` to "Adaptive" while
    the GUI form defaulted it to "Both". It stayed invisible because the GUI
    always set the field explicitly -- but a front end that builds a
    ``BatchConfig`` from its defaults (the CLI) would silently run a different
    analysis from the GUI with no flag in sight.
    """

    def test_roi_method_default_is_one_value_across_all_three(self):
        assert BatchConfig().adaptive_roi_placement == DEFAULT_ROI_METHOD
        assert PipelineState().adaptive_roi_placement == DEFAULT_ROI_METHOD
        assert FormState().adaptive_roi_placement == DEFAULT_ROI_METHOD

    def test_alps_method_default_is_one_value_across_all_three(self):
        assert BatchConfig().alps_method == DEFAULT_ALPS_METHOD
        assert PipelineState().alps_method == DEFAULT_ALPS_METHOD
        assert FormState().alps_method == DEFAULT_ALPS_METHOD

    def test_defaults_are_members_of_their_vocabularies(self):
        assert DEFAULT_ROI_METHOD in ROI_METHOD_OPTIONS
        assert DEFAULT_ALPS_METHOD in ALPS_METHODS

    def test_gui_config_re_exports_the_engine_values(self):
        """``config.X`` must resolve to the engine's value, not a GUI copy."""
        from dti_alps.gui import config

        assert config.DEFAULT_ROI_METHOD is DEFAULT_ROI_METHOD
        assert config.DEFAULT_ALPS_METHOD is DEFAULT_ALPS_METHOD
        assert config.ROI_METHOD_OPTIONS is ROI_METHOD_OPTIONS
        assert config.ALPS_METHODS is ALPS_METHODS


class TestGuiToProtocolConvergence:
    """
    Guard 3: a fully-populated GUI form, exported and read back, is the same
    analysis.

    This is the test that makes "a headless batch is a scaling decision, not a
    scientific one" checkable. It runs the real seam end to end -- FormState ->
    build_batch_state -> write_protocol -> read_protocol -> BatchConfig -- and
    asserts every protocol field matches. If a GUI value stops surviving the
    trip, this fails rather than a cohort quietly being processed two ways.
    """

    def _fully_populated_form(self) -> FormState:
        """Every field set away from its default, so nothing passes by accident."""
        return FormState(
            run_denoising=False,
            run_degibbs=False,
            pe_direction="PA",
            auto_pe_direction=False,
            readout_auto=False,
            readout_raw="0.037",
            rpe_scheme="pair",
            use_synb0=True,
            synb0_output_dir_raw="/data/synb0/OUTPUTS",
            fa_threshold=0.35,
            alps_method="ALPS-PAS",
            adaptive_roi_placement="Standard",
            search_x=4,
            search_y=2,
            search_z=3,
            max_pair_y_offset=2,
            max_pair_z_offset=4,
            output_dir="/home/someone/out",
            staging_enabled=True,
            staging_dir_raw="/fast/local",
            roi_shapes=(RoiShape("sphere", 2.5), RoiShape("square", 6.0)),
            output_flags={"denoised_dwi": False, "tensor": False, "log_file": False},
            cli_options={
                "dwidenoise": {"-nthreads": OptionState(True, "8", "int")},
                "mrdegibbs": {"-nshifts": OptionState(True, "32", "int")},
                "dwifslpreproc": {
                    "-eddy_options": OptionState(True, "--repol", "string"),
                    "-nocleanup": OptionState(True, type="flag"),
                },
                "dwi2tensor": {"-ols": OptionState(True, type="flag")},
                "tensor2metric": {"-modulate": OptionState(True, "FA", "choice")},
                "synb0_eddy": {"niter": OptionState(True, "7", "int")},
                "flirt": {"-dof": OptionState(True, "9", "choice")},
                "fnirt": {"--warpres": OptionState(True, "8,8,8", "string")},
            },
        )

    def test_every_protocol_field_survives_export_and_read(self, tmp_path):
        exported = build_batch_state(self._fully_populated_form(), []).config
        path = tmp_path / "study-protocol.json"
        write_protocol(path, exported)

        reloaded = read_protocol(path)

        for name in sorted(PROTOCOL_FIELDS):
            assert getattr(reloaded, name) == getattr(exported, name), name

    def test_the_two_configs_describe_one_analysis(self, tmp_path):
        exported = build_batch_state(self._fully_populated_form(), []).config
        path = tmp_path / "study-protocol.json"
        write_protocol(path, exported)

        assert protocol_hash(read_protocol(path)) == protocol_hash(exported)

    def test_the_exported_file_carries_no_paths_from_this_machine(self, tmp_path):
        """User story 4: commit it beside the analysis code and hand it over."""
        exported = build_batch_state(self._fully_populated_form(), []).config
        path = tmp_path / "study-protocol.json"
        write_protocol(path, exported)

        text = path.read_text()
        assert "/home/someone/out" not in text
        assert "/fast/local" not in text
        # The synB0 input dataset *is* protocol -- dropping it would silently
        # turn a 10-stage pipeline into a 9-stage one.
        assert "/data/synb0/OUTPUTS" in text


class TestRoiShapeLabel:
    """A list row is worded like the viewer's shape dropdown."""

    def test_labels_carry_kind_and_one_decimal_size(self):
        assert RoiShape("sphere", 2.5).label == "Sphere 2.5mm"
        assert RoiShape("square", 6.0).label == "Square 6.0mm"

    def test_labels_agree_with_the_viewer_for_the_token_the_run_writes(self):
        from dti_alps.gui.viewer_model import roi_display_name
        from dti_alps.processing.results_layout import shape_token

        for shape in (
            RoiShape("sphere", 2.5),
            RoiShape("sphere", 1.0),
            RoiShape("sphere", 6.0),
            RoiShape("square", 2.0),
            RoiShape("square", 4.5),
            RoiShape("square", 10.0),
        ):
            assert roi_display_name(shape_token(shape.kind, shape.size_mm)) == shape.label


class TestRoiShapeVocabularyCoverage:
    """
    Guard 4a: a shape the editor can produce is one a protocol can carry, at
    both ends of each kind's range.
    """

    def test_editor_range_extremes_survive_a_protocol_round_trip(self, tmp_path):
        shapes = (
            RoiShape("sphere", 1.0),
            RoiShape("sphere", 6.0),
            RoiShape("square", 2.0),
            RoiShape("square", 10.0),
        )
        cfg = build_batch_state(FormState(roi_shapes=shapes), []).config
        path = tmp_path / "protocol.json"
        write_protocol(path, cfg)

        assert read_protocol(path).roi_shapes == cfg.roi_shapes
