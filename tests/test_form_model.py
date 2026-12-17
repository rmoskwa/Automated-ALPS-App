"""
Unit tests for the tk-free input/form model (gui/form_model.py).

These build ``FormState`` fixtures and assert the resulting
``BatchState``/``OutputConfig``/``roi_shapes``/CLI-option dicts and
``Readiness`` — no Tkinter or PySide6 object is named and the window is never
instantiated. This suite is the regression net across the eventual Tk->Qt swap,
mirroring ``test_result_model.py`` for the output side.
"""

import shutil
from dataclasses import replace

import pytest

from dti_alps.gui.form_model import (
    EMPTY_FITTED_ROWS,
    NAV_DATA_INPUT,
    NAV_NONE,
    NAV_ROI,
    NAV_SYNB0,
    Blocker,
    FittedFolder,
    FittedFolderView,
    FittedRow,
    FittedRowView,
    FittedStart,
    FormState,
    MatchCounter,
    OptionState,
    Readiness,
    RoiShape,
    add_fitted_folders,
    build_batch_state,
    can_pick_fitted_by_hand,
    changed_pattern_roles,
    clear_fitted_row,
    compute_blockers,
    compute_readiness,
    custom_fitted_patterns,
    fitted_folder_inputs,
    fitted_folder_views,
    fitted_inputs,
    fitted_match_counters,
    fitted_row_views,
    fitted_subjects,
    folder_selected_after_add,
    folder_selected_after_remove,
    hidden_pages,
    merge_discovery,
    pick_fitted_file,
    preflight_query,
    read_fitted_roles,
    remembered_fitted_patterns,
    remove_fitted_folders,
    rows_for_folders,
    visible_fitted_roles,
    with_fitted_pattern,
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
from dti_alps.processing.fitted_maps import (
    DEFAULT_PATTERNS,
    ROLES,
    FittedMapsError,
    check_fitted_run,
    discover_fitted_inputs,
    inspect_fitted_inputs,
    output_enters_fitted_inputs,
)
from dti_alps.processing.state import BatchConfig, BatchState, OutputConfig, PipelineState
from dti_alps.processing.validators import is_readout_valid, validate_runnable
from tests.test_fitted_maps import DWI_NAMES, LAB_SUFFIXES, PAS_SUFFIXES, make_folder, save_map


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
            ready_text="Ready to run 1 subject",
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
        assert blockers == [Blocker("Output folder not set", NAV_DATA_INPUT)]

    def test_empty_roi_shapes_list_names_the_fix(self):
        form = FormState(output_dir="/out", readout_auto=True, roi_shapes=())
        blockers = compute_blockers(form, [_valid_subject()])
        assert blockers == [Blocker("Add at least one ROI shape", NAV_ROI)]

    def test_roi_shapes_blocker_sits_after_output_folder_and_synb0(self):
        form = FormState(use_synb0=True, roi_shapes=())
        assert compute_blockers(form, [_valid_subject()]) == [
            Blocker("Output folder not set", NAV_DATA_INPUT),
            Blocker("synB0 output folder not set", NAV_SYNB0),
            Blocker("Add at least one ROI shape", NAV_ROI),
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
        """Data Input rows (output folder included), then synB0."""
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
            Blocker("Output folder not set", NAV_DATA_INPUT),
            Blocker("synB0 output folder not set", NAV_SYNB0),
        ]

    def test_missing_tools_row_is_last_and_unclickable(self):
        """The environment row sorts after every form row and targets no page."""
        form = FormState(output_dir="", readout_auto=True)
        blockers = compute_blockers(form, [_valid_subject()], ["fnirt"])
        assert blockers == [
            Blocker("Output folder not set", NAV_DATA_INPUT),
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


def _discovered(folder, rows=EMPTY_FITTED_ROWS) -> tuple[FittedRow, ...]:
    """The rows after a folder Browse: discovery looks for every role, as the adapter's does."""
    return merge_discovery(rows, discover_fitted_inputs(str(folder), "Both"))


def _pattern_edited(folder, rows, role, pattern) -> tuple[FittedRow, ...]:
    """The rows after ``role``'s name pattern was edited, as the adapter merges them."""
    return _patterns_changed(
        folder, rows, DEFAULT_PATTERNS, with_fitted_pattern(DEFAULT_PATTERNS, role, pattern)
    )


def _patterns_changed(folder, rows, before, after) -> tuple[FittedRow, ...]:
    """The rows after the name patterns went from ``before`` to ``after``."""
    discovery = discover_fitted_inputs(str(folder), "Both", after)
    return merge_discovery(rows, discovery, roles=changed_pattern_roles(before, after))


def _checked(folder, form: FormState) -> FittedFolder:
    """One listed folder, checked for ``form`` the way the adapter asks the engine to."""
    discovery = discover_fitted_inputs(str(folder), "Both", form.fitted_patterns)
    inputs = fitted_folder_inputs(form, discovery)
    return FittedFolder(str(folder), discovery, inspect_fitted_inputs(inputs, form.alps_method))


def _fitted_form(folder="", **overrides) -> FormState:
    """A form on the fitted start point whose rows a Browse to ``folder`` filled."""
    overrides.setdefault("output_dir", "/out")
    overrides.setdefault("fitted_rows", _discovered(folder) if folder else EMPTY_FITTED_ROWS)
    form = FormState(start_from="fitted", **overrides)
    return replace(form, fitted_folders=(_checked(folder, form),)) if folder else form


def _reuse_form(folder="", **overrides) -> FormState:
    """:func:`_fitted_form` with warp reuse turned on."""
    return _fitted_form(folder, reuse_warp=True, **overrides)


def _row(rows, role) -> FittedRow:
    return next(r for r in rows if r.role == role)


def _paths(rows) -> dict[str, str]:
    return {r.role: r.path for r in rows if r.path}


class TestFittedRowMerge:
    """Hand-picked rows win over discovery (PRD 0030 decision 9)."""

    def test_untouched_form_has_one_empty_row_per_role(self):
        assert [r.role for r in FormState().fitted_rows] == list(ROLES)
        assert _paths(FormState().fitted_rows) == {}

    def test_a_folder_browse_fills_every_row_it_finds(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)

        rows = _discovered(folder)

        assert _paths(rows) == {
            "FA": str(folder / "scan7_FA.nii.gz"),
            "tensor": str(folder / "scan7_tensor.nii.gz"),
            "V1": str(folder / "scan7_V1.nii.gz"),
            "warp": str(folder / "registration" / "scan7_jhu2subject_warp_coef.nii.gz"),
        }
        assert not any(r.picked for r in rows)

    def test_a_folder_browse_leaves_hand_picked_rows_alone_and_fills_the_others(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        rows = pick_fitted_file(EMPTY_FITTED_ROWS, "tensor", "/elsewhere/my_tensor.nii.gz")

        rows = _discovered(folder, rows)

        assert _row(rows, "tensor") == FittedRow(
            "tensor", "/elsewhere/my_tensor.nii.gz", picked=True
        )
        assert _row(rows, "FA").path == str(folder / "scan7_FA.nii.gz")
        assert _row(rows, "V1").path == str(folder / "scan7_V1.nii.gz")

    def test_a_browse_to_another_folder_replaces_discovered_rows(self, tmp_path):
        first = make_folder(tmp_path / "a", suffixes=LAB_SUFFIXES)
        second = make_folder(tmp_path / "b", suffixes=("FA",), warp=False, dwi=())

        rows = _discovered(second, _discovered(first))

        assert _paths(rows) == {"FA": str(second / "scan7_FA.nii.gz")}

    def test_clearing_a_row_lets_the_next_discovery_fill_it(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        rows = pick_fitted_file(EMPTY_FITTED_ROWS, "tensor", "/elsewhere/my_tensor.nii.gz")

        rows = clear_fitted_row(rows, "tensor")

        assert _row(rows, "tensor") == FittedRow("tensor")
        assert _row(_discovered(folder, rows), "tensor") == FittedRow(
            "tensor", str(folder / "scan7_tensor.nii.gz")
        )

    def test_an_ambiguous_result_leaves_the_path_empty_and_keeps_the_matches(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        save_map(folder / "other_FA.nii.gz")

        fa = _row(_discovered(folder), "FA")

        assert fa.path == ""
        assert fa.picked is False
        assert fa.matches == (str(folder / "other_FA.nii.gz"), str(folder / "scan7_FA.nii.gz"))

    def test_picking_a_file_by_hand_settles_an_ambiguous_row(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        save_map(folder / "other_FA.nii.gz")

        rows = pick_fitted_file(_discovered(folder), "FA", str(folder / "other_FA.nii.gz"))

        assert _row(rows, "FA") == FittedRow("FA", str(folder / "other_FA.nii.gz"), picked=True)

    def test_emptying_the_folder_field_empties_the_discovered_rows_only(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        rows = pick_fitted_file(_discovered(folder), "warp", "/elsewhere/warp.nii.gz")

        assert _paths(merge_discovery(rows, None)) == {"warp": "/elsewhere/warp.nii.gz"}


class TestFittedPatternEdit:
    """Editing one role's name pattern re-runs discovery for that role alone (PRD 0030)."""

    def test_only_the_edited_roles_row_takes_the_new_discovery(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        rows = _discovered(folder)
        save_map(folder / "scan7_fractional.nii.gz")
        (folder / "scan7_tensor.nii.gz").unlink()

        rows = _pattern_edited(folder, rows, "FA", "*_fractional.nii.gz")

        assert _row(rows, "FA") == FittedRow("FA", str(folder / "scan7_fractional.nii.gz"))
        # The tensor is gone from the folder, but its row was not looked for again.
        assert _row(rows, "tensor").path == str(folder / "scan7_tensor.nii.gz")

    def test_a_hand_picked_row_is_left_alone_by_its_own_pattern_edit(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        save_map(folder / "scan7_fractional.nii.gz")
        rows = pick_fitted_file(_discovered(folder), "FA", "/elsewhere/my_FA.nii.gz")

        rows = _pattern_edited(folder, rows, "FA", "*_fractional.nii.gz")

        assert _row(rows, "FA") == FittedRow("FA", "/elsewhere/my_FA.nii.gz", picked=True)

    def test_a_pattern_that_matches_nothing_empties_a_discovered_row(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)

        rows = _pattern_edited(folder, _discovered(folder), "FA", "dti_FA.nii.gz")

        assert _row(rows, "FA") == FittedRow("FA")

    def test_a_reset_searches_again_for_each_role_whose_pattern_it_changes(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        custom = {**DEFAULT_PATTERNS, "FA": "dti_FA.nii.gz", "V1": "dti_V1.nii.gz"}
        rows = _patterns_changed(folder, _discovered(folder), DEFAULT_PATTERNS, custom)
        assert _paths(rows).keys() == {"tensor", "warp"}
        (folder / "scan7_tensor.nii.gz").unlink()

        assert changed_pattern_roles(custom, DEFAULT_PATTERNS) == ("FA", "V1")
        rows = _patterns_changed(folder, rows, custom, DEFAULT_PATTERNS)

        assert _paths(rows).keys() == {"FA", "tensor", "V1", "warp"}

    def test_patterns_left_as_they_were_search_for_nothing(self):
        assert changed_pattern_roles(DEFAULT_PATTERNS, dict(DEFAULT_PATTERNS)) == ()

    def test_the_default_patterns_are_the_engines(self):
        assert FormState().fitted_patterns == DEFAULT_PATTERNS
        assert list(FormState().fitted_patterns) == list(ROLES)

    def test_an_edit_changes_that_roles_pattern_only(self):
        patterns = with_fitted_pattern(FormState().fitted_patterns, "FA", " dti_FA.nii.gz ")

        assert patterns == {**DEFAULT_PATTERNS, "FA": "dti_FA.nii.gz"}

    def test_a_blanked_pattern_goes_back_to_its_default(self):
        patterns = with_fitted_pattern(DEFAULT_PATTERNS, "FA", "dti_FA.nii.gz")

        assert with_fitted_pattern(patterns, "FA", "  ") == DEFAULT_PATTERNS

    def test_a_missing_row_names_its_own_pattern(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        patterns = with_fitted_pattern(DEFAULT_PATTERNS, "FA", "dti_FA.nii.gz")
        form = _fitted_form(
            folder,
            fitted_rows=_pattern_edited(folder, _discovered(folder), "FA", "dti_FA.nii.gz"),
            fitted_patterns=patterns,
        )

        assert fitted_row_views(form)[0].detail == "no dti_FA.nii.gz in the folder"

    def test_patterns_reach_neither_the_protocol_file_nor_its_hash(self, tmp_path):
        folder = make_folder(tmp_path)
        custom = with_fitted_pattern(DEFAULT_PATTERNS, "FA", "*_fractional.nii.gz")
        default_config = build_batch_state(_fitted_form(folder), []).config
        custom_config = build_batch_state(_fitted_form(folder, fitted_patterns=custom), []).config
        path = tmp_path / "protocol.json"

        write_protocol(path, custom_config)

        assert "fractional" not in path.read_text()
        assert "pattern" not in path.read_text()
        assert protocol_hash(custom_config) == protocol_hash(default_config)


class TestRememberedFittedPatterns:
    """Name patterns are a remembered preference (PRD 0030 decision 10)."""

    def test_only_patterns_that_differ_from_the_default_are_worth_remembering(self):
        patterns = with_fitted_pattern(DEFAULT_PATTERNS, "tensor", "dti_tensor.nii")

        assert custom_fitted_patterns(patterns) == {"tensor": "dti_tensor.nii"}
        assert custom_fitted_patterns(DEFAULT_PATTERNS) == {}

    def test_remembered_patterns_overlay_the_defaults(self):
        patterns = remembered_fitted_patterns({"tensor": "dti_tensor.nii"})

        assert patterns == {**DEFAULT_PATTERNS, "tensor": "dti_tensor.nii"}

    def test_what_is_not_a_pattern_for_a_known_role_is_ignored(self):
        saved = {"tensor": "", "V1": None, "V2": 3, "no_such_role": "*.nii.gz"}

        assert remembered_fitted_patterns(saved) == DEFAULT_PATTERNS


class TestFittedRowVisibility:
    """Which rows show, and which of them the run reads (PRD 0030 decision 3)."""

    WARP_ROWS = pick_fitted_file(EMPTY_FITTED_ROWS, "warp", "/reg/warp.nii.gz")
    REGISTRATION_ROWS = ("warp", "brain_mask", "dwi_preproc", "bvecs_preproc", "bvals_preproc")

    def test_pas_rows_show_only_for_alps_pas_or_both(self):
        pas = set(PAS_SUFFIXES)

        assert not pas & set(visible_fitted_roles(_fitted_form(alps_method="ALPS-LAB")))
        for method in ("ALPS-PAS", "Both"):
            assert pas <= set(visible_fitted_roles(_fitted_form(alps_method=method)))

    def test_every_registration_row_shows_whichever_way_warp_reuse_goes(self):
        """Toggling warp reuse, or choosing a warp, never adds or removes a row."""
        shown = ("FA", "tensor", "V1", *self.REGISTRATION_ROWS)

        for reuse_warp in (False, True):
            for rows in (EMPTY_FITTED_ROWS, self.WARP_ROWS):
                form = _fitted_form(alps_method="ALPS-LAB", fitted_rows=rows, reuse_warp=reuse_warp)
                assert visible_fitted_roles(form) == shown

    def test_warp_reuse_is_off_until_asked_for(self):
        assert FormState().reuse_warp is False

    @pytest.mark.parametrize("rows", [EMPTY_FITTED_ROWS, WARP_ROWS], ids=["no_warp", "warp"])
    def test_reusing_the_warp_the_run_reads_it_and_the_mask(self, rows):
        """The flag decides, not whether the warp row holds a file."""
        form = _fitted_form(alps_method="ALPS-LAB", fitted_rows=rows, reuse_warp=True)

        assert read_fitted_roles(form) == ("FA", "tensor", "V1", "warp", "brain_mask")

    @pytest.mark.parametrize("rows", [EMPTY_FITTED_ROWS, WARP_ROWS], ids=["no_warp", "warp"])
    def test_not_reusing_the_warp_the_run_reads_the_preprocessed_files(self, rows):
        form = _fitted_form(alps_method="ALPS-LAB", fitted_rows=rows)

        assert read_fitted_roles(form) == (
            "FA",
            "tensor",
            "V1",
            "dwi_preproc",
            "bvecs_preproc",
            "bvals_preproc",
        )

    def test_the_run_takes_only_the_files_of_the_rows_it_reads(self):
        """A row the run does not read keeps its path for the session."""
        rows = self.WARP_ROWS
        for role in ("FA", "L2", "dwi_preproc"):
            rows = pick_fitted_file(rows, role, f"/maps/{role}.nii.gz")
        form = _fitted_form(alps_method="ALPS-LAB", fitted_rows=rows, reuse_warp=True)

        assert fitted_inputs(form) == {"FA": "/maps/FA.nii.gz", "warp": "/reg/warp.nii.gz"}
        (subject,) = fitted_subjects(form)
        assert subject.fitted_inputs == fitted_inputs(form)
        assert _paths(form.fitted_rows)["dwi_preproc"] == "/maps/dwi_preproc.nii.gz"

    def test_a_warp_that_is_not_reused_is_not_a_fitted_input(self):
        """Warp reuse off: the row keeps its warp, and the run registers instead."""
        rows = self.WARP_ROWS
        for role in ("FA", "brain_mask", "dwi_preproc"):
            rows = pick_fitted_file(rows, role, f"/maps/{role}.nii.gz")
        form = _fitted_form(alps_method="ALPS-LAB", fitted_rows=rows)

        assert fitted_inputs(form) == {
            "FA": "/maps/FA.nii.gz",
            "dwi_preproc": "/maps/dwi_preproc.nii.gz",
        }
        (subject,) = fitted_subjects(form)
        assert subject.fitted_inputs == fitted_inputs(form)
        assert _paths(form.fitted_rows)["warp"] == "/reg/warp.nii.gz"


class TestFittedStartPointBuild:
    """build_batch_state() for an ROI-only run (PRD 0028, PRD 0030)."""

    def test_start_point_is_protocol_and_the_fitted_inputs_are_run_placement(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=("FA", "tensor", "V1"))
        form = _reuse_form(folder, alps_method="ALPS-LAB")

        (subject,) = fitted_subjects(form)

        assert build_batch_state(form, [subject]).config.start_from == "fitted"
        assert subject.fitted_inputs == {
            "FA": str(folder / "scan7_FA.nii.gz"),
            "tensor": str(folder / "scan7_tensor.nii.gz"),
            "V1": str(folder / "scan7_V1.nii.gz"),
            "warp": str(folder / "registration" / "scan7_jhu2subject_warp_coef.nii.gz"),
        }

    def test_the_built_state_keeps_each_subjects_own_fitted_inputs(self, tmp_path):
        """The mapping is the subject's, not the configuration's (PRD 0031 decision 4)."""
        form = _fitted_form(make_folder(tmp_path))
        (subject,) = fitted_subjects(form)

        state = build_batch_state(form, [subject])

        assert state.subjects == [subject]
        assert not hasattr(state.config, "fitted_inputs")

    def test_the_tensor_order_is_protocol(self):
        assert build_batch_state(_fitted_form(), []).config.tensor_order == "mrtrix"
        form = _fitted_form(tensor_order="fsl")

        assert build_batch_state(form, []).config.tensor_order == "fsl"

    def test_staging_is_off_in_a_fitted_run(self):
        """The staging controls are hidden; a value left in them is not applied."""
        form = _fitted_form(staging_enabled=True, staging_dir_raw="/fast")

        assert build_batch_state(form, []).config.staging_enabled is False

    def test_saved_protocol_names_the_start_point_and_never_a_fitted_input(self, tmp_path):
        path = tmp_path / "protocol.json"
        folder = make_folder(tmp_path)
        write_protocol(path, build_batch_state(_reuse_form(folder), []).config)

        assert '"start_from": "fitted"' in path.read_text()
        assert "scan7" not in path.read_text()
        assert read_protocol(path).start_from == "fitted"

    def test_inert_early_stage_values_are_still_written(self):
        """Hidden pages keep their values, and the protocol hashes them as today."""
        form = _fitted_form(run_denoising=False, use_synb0=True, synb0_output_dir_raw="/s")

        config = build_batch_state(form, []).config

        assert config.run_denoising is False
        assert config.use_synb0 is True
        assert config.synb0_output_dir == "/s"

    def test_the_subject_comes_from_the_fa_rows_folder_by_the_id_depth_rule(self):
        """Not from the fitted-maps folder, nor from where any other file lives."""
        rows = pick_fitted_file(EMPTY_FITTED_ROWS, "FA", "/data/fitted/sub-01/dwi/x_FA.nii.gz")
        rows = pick_fitted_file(rows, "tensor", "/other/sub-99/x_tensor.nii.gz")
        browsed = FittedFolder("/browsed/sub-50", discover_fitted_inputs("/browsed/sub-50", "Both"))
        form = FormState(
            start_from="fitted", fitted_folders=(browsed,), fitted_rows=rows, id_depth=2
        )

        (subject,) = fitted_subjects(form)
        assert (subject.folder_path, subject.subject_id) == (
            "/data/fitted/sub-01/dwi",
            "sub-01_dwi",
        )

    def test_no_fa_file_is_no_subject(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=("tensor", "V1"))

        assert fitted_subjects(_reuse_form(folder)) == []


def _fitted_start(form: FormState) -> FittedStart:
    """What the adapter asks the engine about the form's fitted inputs."""
    subjects = fitted_subjects(form)
    asked = [(s.fitted_inputs, s.subject_id) for s in subjects] or [(fitted_inputs(form), "")]
    return FittedStart(
        inspection=inspect_fitted_inputs(fitted_inputs(form), form.alps_method),
        output_refused=any(
            output_enters_fitted_inputs(form.output_dir, inputs, subject_id) is not None
            for inputs, subject_id in asked
        ),
    )


def _fitted_blockers(form: FormState, missing_tools=()) -> list[Blocker]:
    return compute_blockers(form, fitted_subjects(form), missing_tools, _fitted_start(form))


def _fitted_readiness(form: FormState, missing_tools=()) -> Readiness:
    return compute_readiness(form, fitted_subjects(form), missing_tools, _fitted_start(form))


def _data_input(*texts: str) -> list[Blocker]:
    return [Blocker(text, NAV_DATA_INPUT) for text in texts]


class TestFittedStartPointReadiness:
    """compute_readiness() / compute_blockers() for an ROI-only run (PRD 0028, PRD 0030)."""

    def test_complete_rows_are_ready_and_say_roi_only(self, tmp_path):
        form = _reuse_form(make_folder(tmp_path), alps_method="Both")

        readiness = _fitted_readiness(form)

        assert readiness.can_run is True
        assert readiness.ready_text == "Ready to run 1 subject (ROI-only)"
        assert _fitted_blockers(form) == []

    def test_raw_start_point_names_the_subject_count(self):
        form = FormState(output_dir="/out")

        assert compute_readiness(form, [_valid_subject()]).ready_text == "Ready to run 1 subject"
        assert (
            compute_readiness(form, [_valid_subject("a"), _valid_subject("b")]).ready_text
            == "Ready to run 2 subjects"
        )

    def test_a_blocked_form_has_no_ready_text(self):
        assert compute_readiness(FormState(), []).ready_text == ""

    def test_nothing_chosen_yet_is_one_blocker(self):
        form = _fitted_form()

        assert _fitted_blockers(form) == _data_input("Missing fitted inputs")
        assert _fitted_readiness(form).can_run is False
        assert _fitted_readiness(form).has_subjects is False

    def test_missing_roles_share_one_blocker(self, tmp_path):
        form = _reuse_form(make_folder(tmp_path, suffixes=("V1",)), alps_method="ALPS-LAB")

        assert _fitted_blockers(form) == _data_input("Missing fitted inputs")
        assert _fitted_readiness(form).can_run is False

    def test_an_ambiguous_role_is_a_blocker_listing_its_matches(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        save_map(folder / "other_FA.nii.gz")

        assert _fitted_blockers(_reuse_form(folder, alps_method="ALPS-LAB")) == _data_input(
            "FA map: more than one match (other_FA.nii.gz, scan7_FA.nii.gz); pick one by hand"
        )

    def test_picking_by_hand_clears_an_ambiguous_blocker(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        save_map(folder / "other_FA.nii.gz")
        rows = pick_fitted_file(_discovered(folder), "FA", str(folder / "scan7_FA.nii.gz"))
        form = _reuse_form(folder, alps_method="ALPS-LAB", fitted_rows=rows)

        assert _fitted_blockers(form) == []
        assert _fitted_readiness(form).can_run is True

    def test_pas_maps_block_only_when_the_alps_method_needs_them(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)

        assert _fitted_blockers(_reuse_form(folder, alps_method="ALPS-LAB")) == []
        for method in ("ALPS-PAS", "Both"):
            assert _fitted_blockers(_reuse_form(folder, alps_method=method)) == _data_input(
                "Missing fitted inputs"
            )

    def test_each_failed_header_check_is_a_named_blocker(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        save_map(folder / "scan7_tensor.nii.gz", volumes=5)
        save_map(folder / "scan7_V1.nii.gz", grid=(9, 9, 9), volumes=3)
        form = _reuse_form(folder, alps_method="ALPS-LAB")

        blockers = _fitted_blockers(form)

        assert [b.target for b in blockers] == [NAV_DATA_INPUT, NAV_DATA_INPUT]
        assert blockers[0].text.startswith("scan7_tensor.nii.gz has dimensions 4x5x6x5")
        assert blockers[1].text.startswith("scan7_V1.nii.gz is on a different grid")
        assert _fitted_readiness(form).can_run is False

    def test_not_reusing_the_warp_the_registration_inputs_are_required(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES, warp=False, dwi=())

        assert _fitted_blockers(_fitted_form(folder, alps_method="ALPS-LAB")) == _data_input(
            "Missing fitted inputs"
        )

    def test_not_reusing_the_warp_rows_with_the_registration_inputs_are_ready(self, tmp_path):
        form = _fitted_form(make_folder(tmp_path, warp=False), alps_method="Both")

        assert _fitted_blockers(form) == []
        assert _fitted_readiness(form).can_run is True

    def test_a_discovered_warp_does_not_stand_in_for_the_registration_inputs(self, tmp_path):
        """Warp reuse off: the warp in the folder is not read, so the run must register."""
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        form = _fitted_form(folder, alps_method="ALPS-LAB")

        assert _fitted_blockers(form) == _data_input("Missing fitted inputs")

        for name in DWI_NAMES:
            (folder / f"scan7_{name}").write_bytes(b"")
        form = _fitted_form(folder, alps_method="ALPS-LAB")

        assert _fitted_blockers(form) == []
        assert _fitted_readiness(form).can_run is True
        (subject,) = fitted_subjects(form)
        assert "warp" not in subject.fitted_inputs

    def test_reusing_the_warp_a_missing_one_is_a_blocker_that_says_so(self, tmp_path):
        """The preprocessed files in the folder do not make up for it."""
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES, warp=False)
        form = _reuse_form(folder, alps_method="ALPS-LAB")

        assert _fitted_blockers(form) == _data_input("No registration warp to reuse")
        assert _fitted_readiness(form).can_run is False

    def test_a_missing_warp_is_listed_after_the_other_missing_inputs(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=("V1",), warp=False)
        form = _reuse_form(folder, alps_method="ALPS-LAB")

        assert _fitted_blockers(form) == _data_input(
            "Missing fitted inputs", "No registration warp to reuse"
        )

    def test_more_than_one_warp_blocks_only_when_the_warp_is_reused(self, tmp_path):
        """Two warps are never guessed between, and never matter to a run that registers."""
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES, warp=False)
        (folder / "registration").mkdir()
        for name in ("a", "b"):
            (folder / "registration" / f"{name}_jhu2subject_warp_coef.nii.gz").write_bytes(b"")

        assert _fitted_blockers(_reuse_form(folder, alps_method="ALPS-LAB")) == _data_input(
            "Registration warp: more than one match (a_jhu2subject_warp_coef.nii.gz, "
            "b_jhu2subject_warp_coef.nii.gz); pick one by hand"
        )
        assert _fitted_blockers(_fitted_form(folder, alps_method="ALPS-LAB")) == []

    def test_files_picked_by_hand_from_other_folders_make_a_ready_run(self, tmp_path):
        """Maps in one folder; the tensor and the warp each from somewhere else."""
        folder = make_folder(tmp_path, suffixes=("FA", "V1"), warp=False, dwi=())
        (tmp_path / "tensors").mkdir()
        (tmp_path / "reg").mkdir()
        save_map(tmp_path / "tensors" / "dt.nii.gz", volumes=6)
        (tmp_path / "reg" / "warp.nii.gz").write_bytes(b"")
        rows = pick_fitted_file(
            EMPTY_FITTED_ROWS, "tensor", str(tmp_path / "tensors" / "dt.nii.gz")
        )
        rows = pick_fitted_file(rows, "warp", str(tmp_path / "reg" / "warp.nii.gz"))
        form = _reuse_form(folder, alps_method="ALPS-LAB", fitted_rows=_discovered(folder, rows))

        assert _fitted_blockers(form) == []
        assert _fitted_readiness(form).can_run is True
        assert fitted_subjects(form)[0].subject_id == "sub-01"

    @pytest.mark.parametrize("where", ["maps", "maps_parent", "tensor"])
    def test_output_into_any_source_directory_is_a_blocker(self, tmp_path, where):
        folder = make_folder(tmp_path, suffixes=("FA", "V1"))
        (tmp_path / "tensors").mkdir()
        save_map(tmp_path / "tensors" / "dt.nii.gz", volumes=6)
        rows = pick_fitted_file(
            EMPTY_FITTED_ROWS, "tensor", str(tmp_path / "tensors" / "dt.nii.gz")
        )
        output = {"maps": folder, "maps_parent": folder.parent, "tensor": tmp_path / "tensors"}
        form = _reuse_form(
            folder,
            alps_method="ALPS-LAB",
            fitted_rows=_discovered(folder, rows),
            output_dir=str(output[where]),
        )

        assert _fitted_blockers(form) == _data_input(
            "Output folder would put results into a folder holding fitted inputs: "
            "choose one elsewhere"
        )
        assert _fitted_readiness(form).can_run is False

    def test_missing_output_folder_still_blocks(self, tmp_path):
        form = _reuse_form(make_folder(tmp_path), alps_method="Both", output_dir="")

        assert _fitted_blockers(form) == _data_input("Output folder not set")

    def test_settings_of_stages_that_will_not_run_never_block(self, tmp_path):
        """Readout time, the reverse-PE image and the synB0 folder belong to hidden pages."""
        form = _reuse_form(
            make_folder(tmp_path),
            alps_method="Both",
            readout_auto=False,
            readout_raw="abc",
            rpe_scheme="pair",
            use_synb0=True,
            synb0_output_dir_raw="",
        )

        assert _fitted_blockers(form) == []
        assert _fitted_readiness(form).can_run is True

    def test_roi_shapes_and_tools_block_as_on_the_raw_start_point(self, tmp_path):
        form = _reuse_form(make_folder(tmp_path), alps_method="Both", roi_shapes=())

        assert _fitted_blockers(form, ["fnirt"]) == [
            Blocker("Add at least one ROI shape", NAV_ROI),
            Blocker("Not on PATH: fnirt — install MRtrix3/FSL", NAV_NONE),
        ]

    def test_raw_subjects_left_in_the_list_do_not_count(self):
        """The hidden subject list is not the input of an ROI-only run."""
        form = _fitted_form()

        assert compute_readiness(form, [_valid_subject()]).can_run is False
        assert compute_blockers(form, [_valid_subject()]) == _data_input("Missing fitted inputs")

    def test_blockers_empty_iff_can_run_and_iff_the_pre_flight_validator_passes(self, tmp_path):
        """The strip, the Run button and the check made on Run cannot disagree."""
        good = make_folder(tmp_path / "a")
        no_fa = make_folder(tmp_path / "b", suffixes=("tensor", "V1"))
        no_tensor = make_folder(tmp_path / "c", suffixes=("FA", "V1"))
        bad_header = make_folder(tmp_path / "d", suffixes=LAB_SUFFIXES)
        save_map(bad_header / "scan7_tensor.nii.gz", volumes=5)
        out = str(tmp_path / "out")
        forms = [
            _reuse_form(good, alps_method="Both", output_dir=out),
            _reuse_form(good, alps_method="Both", output_dir=str(good.parent)),
            _reuse_form(good, alps_method="Both", output_dir=""),
            _reuse_form(good, alps_method="Both", output_dir="/out", roi_shapes=()),
            _reuse_form(no_fa, alps_method="ALPS-LAB", output_dir=out),
            _reuse_form(no_tensor, alps_method="ALPS-LAB", output_dir=out),
            _reuse_form(bad_header, alps_method="ALPS-LAB", output_dir=out),
            _fitted_form(output_dir=out),
        ]

        verdicts = []
        for form in forms:
            subjects = fitted_subjects(form)
            ok, _kind, _payload = validate_runnable(
                subjects, form.output_dir, form.roi_shapes, form.start_from
            )
            if ok:
                try:
                    config = build_batch_state(form, subjects).config
                    check_fitted_run(config, subjects[0])
                except FittedMapsError:
                    ok = False
            assert (_fitted_blockers(form) == []) is _fitted_readiness(form).can_run is ok
            verdicts.append(ok)
        assert verdicts == [True, False, False, False, False, False, False, False]


def _study(tmp_path, *names, **folder_kwargs) -> list[str]:
    """Fitted-maps folders side by side under ``tmp_path/study``, one per name."""
    folders = []
    for name in names:
        made = make_folder(tmp_path / "making" / name, **folder_kwargs)
        (tmp_path / "study").mkdir(exist_ok=True)
        folders.append(shutil.move(str(made), str(tmp_path / "study" / name)))
    return folders


def _list_form(folders, **overrides) -> FormState:
    """
    A form on the fitted start point listing ``folders``, as the adapter keeps it:
    every folder checked, and the rows showing the first.
    """
    overrides.setdefault("output_dir", "/out")
    rows = overrides.pop("fitted_rows", EMPTY_FITTED_ROWS)
    form = FormState(start_from="fitted", **overrides)
    checked = tuple(_checked(folder, form) for folder in folders)
    return replace(form, fitted_folders=checked, fitted_rows=rows_for_folders(rows, checked))


class TestFittedFolderList:
    """Adding and removing fitted-maps folders (PRD 0031 decisions 1, 10, 11)."""

    def test_added_folders_join_the_list_in_order(self, tmp_path):
        a, b, c = _study(tmp_path, "a", "b", "c")

        add = add_fitted_folders(_list_form([a]), [b, c])

        assert (add.paths, add.refusal) == ((b, c), "")

    def test_a_folder_already_listed_is_ignored(self, tmp_path):
        a, b = _study(tmp_path, "a", "b")

        add = add_fitted_folders(_list_form([a]), [a + "/", b, b])

        assert (add.paths, add.refusal) == ((b,), "")

    def test_several_folders_are_removed_at_once(self, tmp_path):
        a, b, c, d = _list_form(_study(tmp_path, "a", "b", "c", "d")).fitted_folders

        assert remove_fitted_folders((a, b, c, d), [2, 0]) == (b, d)

    def test_a_second_folder_is_refused_while_a_row_is_picked_by_hand(self, tmp_path):
        a, b = _study(tmp_path, "a", "b")
        rows = pick_fitted_file(EMPTY_FITTED_ROWS, "tensor", "/elsewhere/t.nii.gz")

        add = add_fitted_folders(_list_form([a], fitted_rows=rows), [b])

        assert add.paths == ()
        assert add.refusal == (
            "A file picked by hand can't be applied to other folders. Clear every row "
            "picked by hand (Tensor), then add the folder again."
        )

    def test_two_folders_at_once_are_refused_onto_rows_picked_by_hand(self, tmp_path):
        a, b = _study(tmp_path, "a", "b")
        rows = pick_fitted_file(EMPTY_FITTED_ROWS, "FA", "/elsewhere/fa.nii.gz")

        assert add_fitted_folders(_list_form([], fitted_rows=rows), [a, b]).refusal

    def test_the_first_folder_is_added_beside_rows_picked_by_hand(self, tmp_path):
        (a,) = _study(tmp_path, "a")
        rows = pick_fitted_file(EMPTY_FITTED_ROWS, "FA", "/elsewhere/fa.nii.gz")

        add = add_fitted_folders(_list_form([], fitted_rows=rows), [a])

        assert (add.paths, add.refusal) == ((a,), "")

    def test_a_duplicate_is_ignored_not_refused(self, tmp_path):
        (a,) = _study(tmp_path, "a")
        rows = pick_fitted_file(EMPTY_FITTED_ROWS, "FA", "/elsewhere/fa.nii.gz")

        add = add_fitted_folders(_list_form([a], fitted_rows=rows), [a])

        assert (add.paths, add.refusal) == ((), "")

    @pytest.mark.parametrize("count, enabled", [(0, True), (1, True), (2, False), (3, False)])
    def test_browse_and_clear_are_enabled_with_at_most_one_folder(self, tmp_path, count, enabled):
        folders = _study(tmp_path, "a", "b", "c")[:count]

        assert can_pick_fitted_by_hand(_list_form(folders)) is enabled

    def test_the_rows_show_the_first_folder(self, tmp_path):
        a, b = _study(tmp_path, "a", "b")

        rows = _list_form([b, a]).fitted_rows

        assert _row(rows, "FA").path == f"{b}/scan7_FA.nii.gz"

    def test_rows_picked_by_hand_outlive_the_last_folder(self, tmp_path):
        (a,) = _study(tmp_path, "a")
        rows = pick_fitted_file(EMPTY_FITTED_ROWS, "FA", "/elsewhere/fa.nii.gz")
        form = _list_form([a], fitted_rows=rows)

        left = rows_for_folders(form.fitted_rows, remove_fitted_folders(form.fitted_folders, [0]))

        assert _paths(left) == {"FA": "/elsewhere/fa.nii.gz"}


class TestFittedFolderSubjects:
    """One subject per listed folder (PRD 0031 decision 4)."""

    def test_each_folder_is_a_subject_with_its_own_paths(self, tmp_path):
        folders = _study(tmp_path, "sub-01", "sub-02", suffixes=LAB_SUFFIXES)
        form = _list_form(folders, alps_method="ALPS-LAB", reuse_warp=True)

        subjects = fitted_subjects(form)

        assert [(s.subject_id, s.folder_path) for s in subjects] == [
            ("sub-01", folders[0]),
            ("sub-02", folders[1]),
        ]
        assert [s.fitted_inputs for s in subjects] == [
            {
                "FA": f"{folder}/scan7_FA.nii.gz",
                "tensor": f"{folder}/scan7_tensor.nii.gz",
                "V1": f"{folder}/scan7_V1.nii.gz",
                "warp": f"{folder}/registration/scan7_jhu2subject_warp_coef.nii.gz",
            }
            for folder in folders
        ]
        assert build_batch_state(form, subjects).subjects == subjects

    def test_a_folder_with_no_fa_is_still_a_subject(self, tmp_path):
        """Nothing is skipped: its issue blocks the run instead."""
        (a,) = _study(tmp_path, "sub-01")
        (b,) = _study(tmp_path, "sub-02", suffixes=("tensor", "V1"))

        assert [s.subject_id for s in fitted_subjects(_list_form([a, b]))] == ["sub-01", "sub-02"]

    def test_subject_ids_follow_the_id_depth_rule(self, tmp_path):
        folders = _study(tmp_path, "sub-01", "sub-02")

        ids = [s.subject_id for s in fitted_subjects(_list_form(folders, id_depth=2))]

        assert ids == ["study_sub-01", "study_sub-02"]

    def test_a_role_the_run_does_not_read_is_not_a_subjects_input(self, tmp_path):
        folders = _study(tmp_path, "sub-01", "sub-02")

        for subject in fitted_subjects(_list_form(folders, alps_method="ALPS-LAB")):
            assert set(subject.fitted_inputs) == {"FA", "tensor", "V1"}


def _statuses(form: FormState) -> list[str]:
    return [view.status for view in fitted_folder_views(form, _fitted_start(form))]


class TestFittedFolderViews:
    """The folder list's rows: Subject ID | Folder | Status (PRD 0031 decisions 8, 9)."""

    def test_each_folder_is_a_row_named_by_the_id_depth_rule(self, tmp_path):
        folders = _study(tmp_path, "sub-01", "sub-02")
        form = _list_form(folders, id_depth=2, reuse_warp=True)

        assert fitted_folder_views(form, _fitted_start(form)) == [
            FittedFolderView("study_sub-01", folders[0], ok=True, status="OK"),
            FittedFolderView("study_sub-02", folders[1], ok=True, status="OK"),
        ]

    def test_a_missing_role_is_an_issue(self, tmp_path):
        (a,) = _study(tmp_path, "sub-01")
        (b,) = _study(tmp_path, "sub-02", suffixes=("FA", "V1"))

        assert _statuses(_list_form([a, b], alps_method="ALPS-LAB", reuse_warp=True)) == [
            "OK",
            "1 missing",
        ]

    def test_an_ambiguous_role_is_an_issue(self, tmp_path):
        a, b = _study(tmp_path, "sub-01", "sub-02")
        save_map(tmp_path / "study" / "sub-01" / "other_FA.nii.gz")

        assert _statuses(_list_form([a, b], reuse_warp=True)) == ["1 ambiguous", "OK"]

    def test_a_failed_header_check_is_an_issue(self, tmp_path):
        a, b = _study(tmp_path, "sub-01", "sub-02")
        save_map(tmp_path / "study" / "sub-02" / "scan7_FA.nii.gz", grid=(9, 9, 9))

        assert _statuses(_list_form([a, b], reuse_warp=True)) == ["OK", "header mismatch"]

    def test_a_role_the_run_does_not_read_is_no_issue(self, tmp_path):
        folders = _study(tmp_path, "sub-01", "sub-02", suffixes=LAB_SUFFIXES)

        lab = _list_form(folders, alps_method="ALPS-LAB", reuse_warp=True)
        both = _list_form(folders, alps_method="Both", reuse_warp=True)

        assert _statuses(lab) == ["OK", "OK"]
        assert _statuses(both) == ["4 missing", "4 missing"]

    def test_the_roles_read_follow_warp_reuse(self, tmp_path):
        (with_warp,) = _study(tmp_path, "sub-01")
        (with_dwi,) = _study(tmp_path, "sub-02", warp=False)
        folders = [with_warp, with_dwi]

        assert _statuses(_list_form(folders, reuse_warp=True)) == ["OK", "1 missing"]
        assert _statuses(_list_form(folders, reuse_warp=False)) == ["3 missing", "OK"]

    def test_no_brain_mask_is_no_issue(self, tmp_path):
        """The one optional role: the run goes ahead without it."""
        folders = _study(tmp_path, "sub-01", "sub-02")

        assert _statuses(_list_form(folders, reuse_warp=True)) == ["OK", "OK"]

    def test_a_single_folders_status_follows_its_rows(self, tmp_path):
        """With one folder the rows are the input, a file picked by hand included."""
        (a,) = _study(tmp_path, "sub-01")
        save_map(tmp_path / "study" / "sub-01" / "other_FA.nii.gz")
        form = _list_form([a], reuse_warp=True)
        assert _statuses(form) == ["1 ambiguous"]

        picked = pick_fitted_file(form.fitted_rows, "FA", f"{a}/scan7_FA.nii.gz")

        assert _statuses(replace(form, fitted_rows=picked)) == ["OK"]

    def test_a_single_folder_with_no_fa_is_named_by_its_own_path(self, tmp_path):
        (a,) = _study(tmp_path, "sub-01", suffixes=("tensor", "V1"))
        form = _list_form([a])

        assert fitted_folder_views(form, _fitted_start(form)) == [
            FittedFolderView("sub-01", a, ok=False, status="8 missing")
        ]

    def test_every_kind_of_issue_is_summarised_together(self, tmp_path):
        (a,) = _study(tmp_path, "sub-01")
        (b,) = _study(tmp_path, "sub-02", suffixes=("FA", "V1", "L2"))
        save_map(tmp_path / "study" / "sub-02" / "other_V1.nii.gz")
        save_map(tmp_path / "study" / "sub-02" / "scan7_L2.nii.gz", grid=(9, 9, 9))

        assert _statuses(_list_form([a, b], reuse_warp=True)) == [
            "OK",
            "4 missing, 1 ambiguous, header mismatch",
        ]

    def test_no_folders_is_no_rows(self):
        assert fitted_folder_views(_list_form([])) == []


class TestFittedFolderReadiness:
    """The readiness strip over two or more folders (PRD 0031 decision 12)."""

    def test_clean_folders_are_ready_and_say_how_many(self, tmp_path):
        form = _list_form(_study(tmp_path, "a", "b", "c"), reuse_warp=True)

        readiness = _fitted_readiness(form)

        assert readiness.can_run is True
        assert readiness.ready_text == "Ready to run 3 subjects (ROI-only)"
        assert _fitted_blockers(form) == []

    def test_every_folder_issue_collapses_into_one_blocker(self, tmp_path):
        (a,) = _study(tmp_path, "a")
        b, c = _study(tmp_path, "b", "c", suffixes=("V1",))
        save_map(tmp_path / "study" / "c" / "other_V1.nii.gz")
        form = _list_form([a, b, c], reuse_warp=True)

        assert _fitted_blockers(form) == _data_input("2 folders have issues")
        assert _fitted_readiness(form).can_run is False
        assert _fitted_readiness(form).all_subjects_valid is False

    def test_one_folder_with_an_issue_is_worded_in_the_singular(self, tmp_path):
        (a,) = _study(tmp_path, "a")
        (b,) = _study(tmp_path, "b", suffixes=("V1",))

        assert _fitted_blockers(_list_form([a, b], reuse_warp=True)) == _data_input(
            "1 folder has issues"
        )

    def test_the_first_folders_rows_do_not_add_blockers_of_their_own(self, tmp_path):
        (a,) = _study(tmp_path, "a", suffixes=("V1",))
        (b,) = _study(tmp_path, "b")

        assert _fitted_blockers(_list_form([a, b], reuse_warp=True)) == _data_input(
            "1 folder has issues"
        )

    def test_the_output_folder_is_still_refused_inside_any_folder(self, tmp_path):
        a, b = _study(tmp_path, "a", "b")
        form = _list_form([a, b], reuse_warp=True, output_dir=f"{b}/results")

        assert [blocker.text for blocker in _fitted_blockers(form)] == [
            "Output folder would put results into a folder holding fitted inputs: "
            "choose one elsewhere"
        ]
        assert _fitted_readiness(form).can_run is False


def _shown(form: FormState) -> dict[str, FittedRowView]:
    return {view.role: view for view in fitted_row_views(form, _fitted_start(form))}


class TestSelectedFolderTable:
    """The role table shows the selected folder (PRD 0031 decision 9)."""

    def test_the_table_shows_the_selected_folders_files(self, tmp_path):
        a, b = _study(tmp_path, "sub-01", "sub-02")

        views = _shown(_list_form([a, b], reuse_warp=True, selected_fitted_folder=1))

        assert views["FA"].path == f"{b}/scan7_FA.nii.gz"
        assert views["FA"].status == "found"

    def test_the_table_shows_the_selected_folders_issues(self, tmp_path):
        (a,) = _study(tmp_path, "sub-01")
        (b,) = _study(tmp_path, "sub-02", suffixes=("FA", "V1"))
        save_map(tmp_path / "study" / "sub-02" / "other_V1.nii.gz")

        views = _shown(
            _list_form([a, b], alps_method="ALPS-LAB", reuse_warp=True, selected_fitted_folder=1)
        )

        assert {role: view.status for role, view in views.items() if role in ROLES[:3]} == {
            "FA": "found",
            "tensor": "missing",
            "V1": "ambiguous",
        }

    def test_an_ambiguous_row_of_several_folders_is_fixed_by_the_pattern_alone(self, tmp_path):
        """Nothing is picked by hand with two or more folders (PRD 0031 decision 10)."""
        a, b = _study(tmp_path, "sub-01", "sub-02")
        save_map(tmp_path / "study" / "sub-01" / "other_FA.nii.gz")

        views = _shown(_list_form([a, b], reuse_warp=True))

        assert views["FA"].detail == (
            "more than one match (other_FA.nii.gz, scan7_FA.nii.gz): narrow the name pattern"
        )

    def test_the_selected_folders_header_problems_reach_its_rows(self, tmp_path):
        a, b = _study(tmp_path, "a", "b")
        save_map(tmp_path / "study" / "b" / "scan7_L2.nii.gz", grid=(9, 9, 9))

        first = _shown(_list_form([a, b], reuse_warp=True))
        second = _shown(_list_form([a, b], reuse_warp=True, selected_fitted_folder=1))

        assert (first["L2"].status, second["L2"].status) == ("found", "problem")

    def test_a_selection_past_the_end_shows_the_last_folder(self, tmp_path):
        """As after removing the selected folder from the end of the list."""
        a, b = _study(tmp_path, "sub-01", "sub-02")

        views = _shown(_list_form([a, b], reuse_warp=True, selected_fitted_folder=5))

        assert views["FA"].path == f"{b}/scan7_FA.nii.gz"

    def test_after_an_add_the_first_affected_folder_is_selected(self, tmp_path):
        (a,) = _study(tmp_path, "sub-01")
        b, c = _study(tmp_path, "sub-02", "sub-03", suffixes=("V1",))
        form = _list_form([a, b, c], reuse_warp=True)

        assert folder_selected_after_add(form, _fitted_start(form)) == 1

    def test_after_an_add_with_no_issue_the_first_folder_is_selected(self, tmp_path):
        form = _list_form(
            _study(tmp_path, "a", "b", "c"), reuse_warp=True, selected_fitted_folder=2
        )

        assert folder_selected_after_add(form, _fitted_start(form)) == 0

    def test_a_remove_keeps_the_selected_folder_selected(self, tmp_path):
        form = _list_form(_study(tmp_path, "a", "b", "c", "d"), selected_fitted_folder=2)

        assert folder_selected_after_remove(form, [0, 3]) == 1

    def test_removing_the_selected_folder_selects_the_one_in_its_place(self, tmp_path):
        form = _list_form(_study(tmp_path, "a", "b", "c", "d"), selected_fitted_folder=1)

        assert folder_selected_after_remove(form, [2, 1]) == 1

    def test_removing_the_selected_folder_at_the_end_selects_the_new_last(self, tmp_path):
        form = _list_form(_study(tmp_path, "a", "b", "c"), selected_fitted_folder=2)

        assert folder_selected_after_remove(form, [2]) == 1

    def test_with_one_folder_the_table_shows_the_rows(self, tmp_path):
        """As before the list: a file picked by hand shows, whatever is selected."""
        (a,) = _study(tmp_path, "sub-01")
        rows = pick_fitted_file(EMPTY_FITTED_ROWS, "FA", f"{a}/scan7_FA.nii.gz")

        views = _shown(_list_form([a], fitted_rows=rows, selected_fitted_folder=3))

        assert (views["FA"].path, views["FA"].detail) == (f"{a}/scan7_FA.nii.gz", "picked by hand")
        assert views["tensor"].path == f"{a}/scan7_tensor.nii.gz"


def _counts(form: FormState) -> dict[str, str]:
    return {role: counter.text for role, counter in fitted_match_counters(form).items()}


class TestFittedMatchCounters:
    """The N/M counter beside each name pattern (PRD 0031 decision 13)."""

    def test_n_counts_the_folders_where_the_pattern_matches_exactly_one_file(self, tmp_path):
        a, b = _study(tmp_path, "a", "b")
        (c,) = _study(tmp_path, "c", suffixes=("FA", "tensor", "V1", "L2", "L3", "V2"))
        save_map(tmp_path / "study" / "b" / "other_V3.nii.gz")

        counters = fitted_match_counters(_list_form([a, b, c], reuse_warp=True))

        assert counters["FA"] == MatchCounter("FA", matched=3, folders=3)
        assert counters["V3"] == MatchCounter("V3", matched=1, folders=3)
        assert counters["V3"].text == "1/3"

    @pytest.mark.parametrize("count", [0, 1])
    def test_no_counter_below_two_folders(self, tmp_path, count):
        folders = _study(tmp_path, "a", "b")[:count]

        assert fitted_match_counters(_list_form(folders, reuse_warp=True)) == {}

    def test_no_counter_on_a_row_the_run_does_not_read(self, tmp_path):
        folders = _study(tmp_path, "a", "b")

        reusing = fitted_match_counters(_list_form(folders, reuse_warp=True))
        registering = fitted_match_counters(_list_form(folders, reuse_warp=False))
        lab = fitted_match_counters(_list_form(folders, alps_method="ALPS-LAB", reuse_warp=True))

        assert list(reusing) == ["FA", "tensor", "V1", "L2", "L3", "V2", "V3", "warp", "brain_mask"]
        assert list(registering) == [
            "FA", "tensor", "V1", "L2", "L3", "V2", "V3",
            "dwi_preproc", "bvecs_preproc", "bvals_preproc",
        ]  # fmt: skip
        assert list(lab) == ["FA", "tensor", "V1", "warp", "brain_mask"]

    def test_a_counter_is_incomplete_when_a_folder_misses_the_pattern(self, tmp_path):
        (a,) = _study(tmp_path, "a")
        (b,) = _study(tmp_path, "b", suffixes=("FA", "tensor"))

        counters = fitted_match_counters(_list_form([a, b], alps_method="ALPS-LAB"))

        assert {role: c.incomplete for role, c in counters.items()} == {
            "FA": False,
            "tensor": False,
            "V1": True,
            "dwi_preproc": True,
            "bvecs_preproc": True,
            "bvals_preproc": True,
        }

    def test_header_problems_leave_every_counter_full(self, tmp_path):
        """They belong to the folder, which is amber while every counter reads M/M."""
        (a,) = _study(tmp_path, "a", warp=False)
        (b,) = _study(tmp_path, "b", warp=False)
        save_map(tmp_path / "study" / "b" / "scan7_FA.nii.gz", grid=(9, 9, 9))
        form = _list_form([a, b])

        assert _statuses(form) == ["OK", "header mismatch"]
        assert set(_counts(form).values()) == {"2/2"}


class TestPreflightQuery:
    """What the adapter asks the engine's preflight: route, start point, warp reuse."""

    def test_raw_start_point_asks_by_route(self):
        assert preflight_query(FormState(use_synb0=True)) == (True, "raw", False)

    def test_fitted_start_point_passes_on_the_warp_reuse_choice(self, tmp_path):
        """The flag, whatever the warp row holds: off means registration's tools are asked for."""
        with_warp = make_folder(tmp_path / "a")
        without = make_folder(tmp_path / "b", warp=False)

        for folder in (with_warp, without):
            assert preflight_query(_reuse_form(folder)) == (False, "fitted", True)
            assert preflight_query(_fitted_form(folder)) == (False, "fitted", False)

    def test_fitted_start_point_never_takes_the_synb0_route(self):
        assert preflight_query(_fitted_form(use_synb0=True)) == (False, "fitted", False)


class TestFittedRowViews:
    """fitted_row_views(): the rows Data Input draws, each with its status."""

    def _views(self, form: FormState) -> list[FittedRowView]:
        return fitted_row_views(form, _fitted_start(form))

    def test_an_untouched_form_asks_for_what_registration_reads(self):
        """Warp reuse starts off: the warp and brain-mask rows are not read."""
        assert self._views(_fitted_form(alps_method="ALPS-LAB")) == [
            FittedRowView("FA", "FA map", "", "missing", "no file chosen"),
            FittedRowView("tensor", "Tensor", "", "missing", "no file chosen"),
            FittedRowView("V1", "V1 map", "", "missing", "no file chosen"),
            FittedRowView("warp", "Registration warp", "", "not_read", "warp reuse is off"),
            FittedRowView("brain_mask", "Brain mask", "", "not_read", "warp reuse is off"),
            FittedRowView(
                "dwi_preproc", "Preprocessed diffusion data", "", "missing", "no file chosen"
            ),
            FittedRowView("bvecs_preproc", "Preprocessed bvecs", "", "missing", "no file chosen"),
            FittedRowView("bvals_preproc", "Preprocessed bvals", "", "missing", "no file chosen"),
        ]

    def test_reusing_the_warp_an_empty_warp_row_is_missing(self, tmp_path):
        views = self._views(_reuse_form(alps_method="ALPS-LAB"))

        assert [(v.role, v.status, v.detail) for v in views[3:5]] == [
            ("warp", "missing", "no file chosen"),
            ("brain_mask", "note", "optional"),
        ]

        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES, warp=False)
        warp = next(v for v in self._views(_reuse_form(folder)) if v.role == "warp")

        assert (warp.status, warp.detail) == (
            "missing",
            "no registration/*_jhu2subject_warp_coef.nii.gz in the folder",
        )

    def test_a_warp_that_is_not_reused_is_greyed_out_with_its_path_kept(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        (folder / "registration" / "scan7_brain_mask.nii.gz").write_bytes(b"")

        views = self._views(_fitted_form(folder, alps_method="ALPS-LAB"))

        assert [(v.role, v.path, v.status, v.detail) for v in views[3:5]] == [
            (
                "warp",
                str(folder / "registration" / "scan7_jhu2subject_warp_coef.nii.gz"),
                "not_read",
                "warp reuse is off",
            ),
            (
                "brain_mask",
                str(folder / "registration" / "scan7_brain_mask.nii.gz"),
                "not_read",
                "warp reuse is off",
            ),
        ]

    def test_found_rows_show_their_path_and_the_mask_row_is_optional(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        warp = folder / "registration" / "scan7_jhu2subject_warp_coef.nii.gz"

        assert self._views(_reuse_form(folder, alps_method="ALPS-LAB")) == [
            FittedRowView("FA", "FA map", str(folder / "scan7_FA.nii.gz"), "found"),
            FittedRowView("tensor", "Tensor", str(folder / "scan7_tensor.nii.gz"), "found"),
            FittedRowView("V1", "V1 map", str(folder / "scan7_V1.nii.gz"), "found"),
            FittedRowView("warp", "Registration warp", str(warp), "found"),
            FittedRowView("brain_mask", "Brain mask", "", "note", "optional"),
            *(
                FittedRowView(role, label, "", "not_read", "not needed with warp reuse")
                for role, label in (
                    ("dwi_preproc", "Preprocessed diffusion data"),
                    ("bvecs_preproc", "Preprocessed bvecs"),
                    ("bvals_preproc", "Preprocessed bvals"),
                )
            ),
        ]

    def test_a_row_the_run_does_not_read_says_so_whatever_it_holds(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        rows = pick_fitted_file(_discovered(folder), "dwi_preproc", "/maps/dwi.nii.gz")

        views = self._views(_reuse_form(folder, alps_method="ALPS-LAB", fitted_rows=rows))

        dwi = next(v for v in views if v.role == "dwi_preproc")
        assert (dwi.path, dwi.status, dwi.detail) == (
            "/maps/dwi.nii.gz",
            "not_read",
            "not needed with warp reuse",
        )

    def test_a_hand_picked_row_says_so(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        rows = pick_fitted_file(_discovered(folder), "FA", str(folder / "scan7_FA.nii.gz"))

        views = self._views(_reuse_form(folder, alps_method="ALPS-LAB", fitted_rows=rows))

        assert [(v.status, v.detail) for v in views[:2]] == [
            ("found", "picked by hand"),
            ("found", ""),
        ]

    def test_missing_and_ambiguous_rows_are_marked(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=("FA", "V1"))
        save_map(folder / "other_FA.nii.gz")

        views = self._views(_reuse_form(folder, alps_method="ALPS-LAB"))

        assert [(v.path, v.status, v.detail) for v in views[:2]] == [
            (
                "",
                "ambiguous",
                "more than one match (other_FA.nii.gz, scan7_FA.nii.gz): "
                "narrow the name pattern or pick one by hand",
            ),
            ("", "missing", "no *_tensor.nii.gz in the folder"),
        ]

    def test_an_ambiguous_brain_mask_is_a_note_and_does_not_block(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        for name in ("a", "b"):
            (folder / "registration" / f"{name}_brain_mask.nii.gz").write_bytes(b"")
        form = _reuse_form(folder, alps_method="ALPS-LAB")

        mask = next(v for v in self._views(form) if v.role == "brain_mask")

        assert (mask.role, mask.status) == ("brain_mask", "note")
        assert mask.detail == (
            "optional: more than one match (a_brain_mask.nii.gz, b_brain_mask.nii.gz), "
            "so none is used"
        )
        assert _fitted_blockers(form) == []

    def test_a_failed_header_check_shows_on_the_offending_row(self, tmp_path):
        folder = make_folder(tmp_path, suffixes=LAB_SUFFIXES)
        save_map(folder / "scan7_tensor.nii.gz", volumes=5)

        views = self._views(_reuse_form(folder, alps_method="ALPS-LAB"))

        assert [v.status for v in views[:3]] == ["found", "problem", "found"]
        assert views[1].detail.startswith("scan7_tensor.nii.gz has dimensions")


class TestHiddenPages:
    """hidden_pages(): the sidebar entries that do not affect the run."""

    def test_raw_start_point_hides_the_other_route(self):
        assert hidden_pages(FormState()) == {"synb0", "eddy"}
        assert hidden_pages(FormState(use_synb0=True)) == {"dwifslpreproc"}

    @pytest.mark.parametrize("use_synb0", [False, True])
    def test_fitted_start_point_hides_every_stage_that_will_not_run(self, use_synb0):
        assert hidden_pages(_fitted_form(use_synb0=use_synb0)) == {
            "synb0",
            "dwidenoise",
            "mrdegibbs",
            "dwifslpreproc",
            "eddy",
            "dwi2tensor",
            "tensor2metric",
        }
