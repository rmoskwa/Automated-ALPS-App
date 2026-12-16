"""
Toolkit-free input/form model — the mirror image of ``result_model``.

Where :class:`~dti_alps.gui.result_model.ResultModel` maps *worker messages ->
view-intents*, this module maps a *form-state snapshot -> domain objects*. The
``gui/app.py`` Qt adapter reads its widgets into a :class:`FormState`, then
calls :func:`build_batch_state` (on Run) and :func:`compute_readiness` (on any
input change, for the live Run button). Because this input-mapping logic is
toolkit-agnostic, the Tk-to-Qt port (PRD 0013) reused it unchanged — the Qt
adapter fills the **same** ``FormState`` and calls the **same** functions the
former Tk adapter did.

Naming honesty: unlike its ``result_model``/``viewer_model`` siblings this is
**not** a stateful ``*Model`` class — it is a module of pure functions plus
frozen dataclasses. The symmetry with them is at the *seam* level (toolkit-free
presentation logic the adapter delegates to), not the *shape* level: the form
lives in the widgets, so the model is a snapshot-at-decision-time, not a second
source of truth. It imports only ``processing`` types, ``processing.validators``,
``processing.constants``, ``processing.results_layout``, the plain-data result of
``processing.fitted_maps`` inspection, the toolkit-free ``gui.config`` constants and
``dataclasses`` — never ``tkinter`` or ``PySide6``.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..processing.constants import (
    DEFAULT_ALPS_METHOD,
    DEFAULT_PE_DIRECTION,
    DEFAULT_READOUT_TIME,
    DEFAULT_ROI_METHOD,
    DEFAULT_RPE_SCHEME,
    FA_THRESHOLD,
    ROI_SHAPE_SIZES,
    START_FROM_FITTED,
    START_FROM_RAW,
    AdaptiveSearchConfig,
)
from ..processing.discovery import (
    DEFAULT_ID_DEPTH,
    SubjectFiles,
    subject_id_from_path,
    subjects_missing_reverse_pe,
)
from ..processing.fitted_maps import (
    AMBIGUOUS,
    FOUND,
    MISSING,
    FittedDiscovery,
    FittedFile,
    FittedInputsInspection,
)
from ..processing.results_layout import DEFAULT_SPHERE_RADIUS
from ..processing.state import BatchConfig, BatchState, OutputConfig
from ..processing.validators import is_readout_valid, resolve_readout_time
from . import config


@dataclass(frozen=True)
class OptionState:
    """
    Snapshot of one CLI option's widgets, keyed under ``stage -> option name``.

    ``value`` is always the raw entry string (every value widget is a text
    field); ``type`` is the option's declared type (``"flag"``, ``"int"``, or a
    plain value type). :func:`build_batch_state` applies the flag/coerce/skip
    rules to this — the adapter never interprets it.
    """

    enabled: bool
    value: str = ""
    type: str = "value"


@dataclass(frozen=True)
class RoiShape:
    """
    One entry of the ROI shapes list (PRD 0025): a kind plus a size in mm.

    ``size_mm`` is the kind's one size — a sphere's radius, a square's side
    length. The editor's draft and every list row are the same value type, so
    "is the draft already in the list" is plain equality.
    """

    kind: str  # a key of ROI_SHAPE_SIZES: "sphere" or "square"
    size_mm: float

    @property
    def geometry(self) -> dict[str, str | float]:
        """The engine contract value carried in ``BatchConfig.roi_shapes``."""
        size_key = ROI_SHAPE_SIZES[self.kind][0]
        return {"type": self.kind, size_key: self.size_mm}

    @property
    def label(self) -> str:
        """The row text, worded like the viewer: ``Sphere 2.5mm``, ``Square 6.0mm``."""
        return f"{self.kind.capitalize()} {self.size_mm:.1f}mm"


# What the ROI shapes list holds on an untouched form: the literature-standard
# 2.5 mm radius sphere.
DEFAULT_ROI_SHAPES: tuple[RoiShape, ...] = (RoiShape("sphere", DEFAULT_SPHERE_RADIUS),)

# The size the shape editor shows when a kind is chosen. The square starts at
# 6.0 mm: a 3x3 block that is genuinely 6 mm across on 2 mm voxels.
ROI_EDITOR_START_SIZES: dict[str, float] = {"sphere": DEFAULT_SPHERE_RADIUS, "square": 6.0}


@dataclass(frozen=True)
class Readiness:
    """
    Structured result of :func:`compute_readiness`.

    ``can_run`` is the overall Run-button decision; the remaining flags are the
    individual conditions behind it, so a future adapter can surface *why* a run
    is blocked without re-deriving them. The Qt adapter reads ``can_run`` for the
    button; :func:`compute_blockers` turns the same conditions into the readiness
    strip's to-do rows.
    """

    can_run: bool
    has_subjects: bool
    all_subjects_valid: bool
    has_output_dir: bool
    readout_valid: bool
    synb0_dir_valid: bool
    tools_available: bool = True
    reverse_pe_available: bool = True
    has_roi_shapes: bool = True
    # False only on the fitted start point, when the output folder would put
    # results into the fitted-maps folder.
    output_dir_allowed: bool = True
    # The strip's ready line, worded here; empty unless ``can_run``.
    ready_text: str = ""


# Semantic navigation targets for a blocker row — the on-disk page ids the Qt
# adapter already registers (``_register_page``), so ``compute_blockers`` names
# *where* to send the user without importing a widget or a nav method. The
# adapter maps each token to the matching ``_show_*`` call.
NAV_DATA_INPUT = "data"
NAV_SYNB0 = "synb0"
NAV_ROI = "roi"
# The one blocker no page can fix: a missing external tool is an install
# problem, not a form field. The adapter renders this row as plain text rather
# than a link, so it never offers a click that would go nowhere.
NAV_NONE = ""


@dataclass(frozen=True)
class Blocker:
    """
    One outstanding-requirement row for the readiness strip.

    ``text`` is the fully-phrased, descriptive to-do line (the presentation model
    owns the wording); ``target`` is a semantic page id (``NAV_*``) the adapter
    routes to when the row is clicked. Toolkit-free: no colour, icon, or widget
    lives here — the adapter renders the neutral marker and link style.
    """

    text: str
    target: str


@dataclass(frozen=True)
class FittedStart:
    """
    The engine's answers about the fitted inputs of an ROI-only run.

    Like ``missing_tools`` these are passed *in*: all read the filesystem, so
    the adapter asks the engine and this module stays pure. ``discovery`` is
    :func:`~dti_alps.processing.fitted_maps.discover_fitted_inputs` for the
    form's fitted-maps folder and ALPS method; its ``paths`` are the run's
    fitted inputs. ``inspection`` is
    :func:`~dti_alps.processing.fitted_maps.inspect_fitted_inputs` for those,
    and ``output_refused`` says whether
    :func:`~dti_alps.processing.fitted_maps.output_enters_fitted_inputs` named
    a directory for the form's output folder.
    """

    discovery: FittedDiscovery
    inspection: FittedInputsInspection
    output_refused: bool = False

    @property
    def inputs(self) -> dict[str, str]:
        """The fitted inputs the run would take: role -> path."""
        return self.discovery.paths

    @property
    def ok(self) -> bool:
        """
        True when the fitted inputs can start a run: nothing required is
        missing or ambiguous in the folder, and the files found pass inspection.
        """
        return self.discovery.complete and self.inspection.ok


@dataclass(frozen=True)
class FormState:
    """
    A frozen snapshot of every widget-backed scalar form field.

    Holds *raw widget values* — e.g. ``readout_auto`` + ``readout_raw`` rather
    than a resolved float, and ``synb0_output_dir_raw`` rather than a
    ``None``-ed path. All interpretation (resolving readout time, mapping the
    ROI shapes list to geometry, coercing/skipping CLI values, emptying the synB0/staging dirs to
    ``None``) happens inside :func:`build_batch_state`, the one tested place. The
    adapter's only job is a mechanical widget-value read; the defaults here just
    ease fixture construction — the adapter always sets every field explicitly.
    """

    run_denoising: bool = True
    run_degibbs: bool = True
    pe_direction: str = DEFAULT_PE_DIRECTION
    auto_pe_direction: bool = True
    readout_auto: bool = True
    readout_raw: str = str(DEFAULT_READOUT_TIME)
    rpe_scheme: str = DEFAULT_RPE_SCHEME
    use_synb0: bool = False
    synb0_output_dir_raw: str = ""
    fa_threshold: float = FA_THRESHOLD
    alps_method: str = DEFAULT_ALPS_METHOD
    adaptive_roi_placement: str = DEFAULT_ROI_METHOD
    # Adaptive search envelope, as five raw widget scalars. Assembled into an
    # AdaptiveSearchConfig (where the 1-4 guard fires) in build_batch_state.
    # Defaults track the AdaptiveSearchConfig defaults so an untouched form
    # reproduces today's placement.
    search_x: int = AdaptiveSearchConfig().search_x
    search_y: int = AdaptiveSearchConfig().search_y
    search_z: int = AdaptiveSearchConfig().search_z
    max_pair_y_offset: int = AdaptiveSearchConfig().max_pair_y_offset
    max_pair_z_offset: int = AdaptiveSearchConfig().max_pair_z_offset
    output_dir: str = ""
    staging_enabled: bool = False
    staging_dir_raw: str = ""
    # Where the run starts (PRD 0028). On the fitted start point the run is
    # ROI-only: its one subject is ``fitted_dir_raw``, named by ``id_depth``, and
    # every early-stage field above is inert (kept, written to the protocol,
    # never a Run blocker).
    start_from: str = START_FROM_RAW
    fitted_dir_raw: str = ""
    id_depth: int = DEFAULT_ID_DEPTH
    # The ROI shapes list, in insertion order — the order the run processes.
    roi_shapes: tuple[RoiShape, ...] = DEFAULT_ROI_SHAPES
    # Output-retention booleans keyed by artifact (denoised_dwi, tensor, ...).
    output_flags: dict[str, bool] = field(default_factory=dict)
    # stage -> option name -> OptionState.
    cli_options: dict[str, dict[str, OptionState]] = field(default_factory=dict)


def _collect_cli_options(stage_options: dict[str, OptionState]) -> dict:
    """
    Apply the flag/coerce/skip rules for one stage's options.

    Skip when not enabled; a ``flag`` type emits ``True``; otherwise emit the
    value, coercing ``int`` types via ``int(...)`` and silently skipping empty
    strings and un-parseable ints. Reproduces ``_collect_cli_options`` verbatim.
    """
    options: dict = {}
    for option_name, opt in stage_options.items():
        if not opt.enabled:
            continue
        if opt.type == "flag":
            options[option_name] = True
        else:
            value = opt.value
            if value:  # Only add non-empty values
                if opt.type == "int":
                    try:
                        options[option_name] = int(value)
                    except ValueError:
                        pass  # Skip invalid int
                else:
                    options[option_name] = value
    return options


def collect_output_config(flags: dict[str, bool]) -> OutputConfig:
    """
    Build ``OutputConfig`` from the retention flags, per-key default-true.

    Only the keys the GUI exposes are read; ``b0_image`` and ``brain_mask`` are
    never surfaced, so they keep their ``OutputConfig`` defaults — matching
    ``_collect_output_config`` exactly. Public because the adapter also needs the
    output config on its own (deciding whether to delete the log file), not only
    as part of a full ``build_batch_state``.
    """
    return OutputConfig(
        denoised_dwi=flags.get("denoised_dwi", True),
        degibbs_dwi=flags.get("degibbs_dwi", True),
        preprocessed_dwi=flags.get("preprocessed_dwi", True),
        preprocessed_bvecs=flags.get("preprocessed_bvecs", True),
        tensor=flags.get("tensor", True),
        fa_map=flags.get("fa_map", True),
        eigenvector_maps=flags.get("eigenvector_maps", True),
        fa_brain=flags.get("fa_brain", True),
        affine_matrix=flags.get("affine_matrix", True),
        warp_coefficients=flags.get("warp_coefficients", True),
        inverse_warp=flags.get("inverse_warp", True),
        roi_masks=flags.get("roi_masks", True),
        log_file=flags.get("log_file", True),
    )


def is_fitted(form_state: FormState) -> bool:
    """True when the form describes an ROI-only run."""
    return form_state.start_from == START_FROM_FITTED


def fitted_subjects(form_state: FormState) -> list[SubjectFiles]:
    """
    The subject list of an ROI-only run: the fitted-maps folder, or nothing.

    The twin of the discovered subject list on the raw start point, so the
    adapter hands one list to every function here whichever start point is
    chosen. The subject carries no DWI -- its inputs are the folder's maps, which
    the engine's fitted-maps inspection answers for -- and its id comes from the
    folder path through the same ID-depth rule discovery uses.
    """
    folder = form_state.fitted_dir_raw
    if not folder:
        return []
    return [
        SubjectFiles(
            folder_path=folder, subject_id=subject_id_from_path(folder, form_state.id_depth)
        )
    ]


def hidden_pages(form_state: FormState) -> frozenset[str]:
    """
    The sidebar page ids to hide: the ones that cannot affect this run.

    On the raw start point that is the other preprocessing route's pages. On
    the fitted one it is every page of a stage that will not run, whichever
    route the hidden synB0 checkbox still holds.
    """
    if is_fitted(form_state):
        return config.FITTED_HIDDEN_PAGES
    return config.STANDARD_ONLY_PAGES if form_state.use_synb0 else config.SYNB0_ONLY_PAGES


# The checklist statuses the engine's inspection has no word for: a failed
# header check, and a line of information that is neither good nor bad.
CHECK_PROBLEM = "problem"
CHECK_NOTE = "note"


@dataclass(frozen=True)
class ChecklistRow:
    """
    One line of the fitted-maps folder checklist on Data Input.

    ``status`` is the engine's ``FOUND``, ``MISSING`` or ``AMBIGUOUS``, or
    :data:`CHECK_PROBLEM` or :data:`CHECK_NOTE`. The adapter picks the marker
    and colour from it; the wording is here.
    """

    text: str
    status: str


def _match_names(item: FittedFile) -> str:
    """The file names an ambiguous name pattern matched, for display."""
    return ", ".join(os.path.basename(m) for m in item.matches)


def _checklist_file(item: FittedFile) -> ChecklistRow:
    if item.status == FOUND and item.path is not None:
        return ChecklistRow(f"{item.role}: {os.path.basename(item.path)}", FOUND)
    if item.status == AMBIGUOUS:
        return ChecklistRow(f"{item.role}: more than one match ({_match_names(item)})", AMBIGUOUS)
    return ChecklistRow(f"{item.role}: missing ({item.pattern})", MISSING)


def fitted_checklist(fitted: FittedStart | None) -> list[ChecklistRow]:
    """
    What the chosen fitted-maps folder holds for the run, as display rows.

    Every map the ALPS method requires, found or not; then registration: either
    the warp being reused (with how to force a fresh registration), or the
    preprocessed DWI and gradients the run requires to register; then each
    failed header check. Empty until a folder is chosen.
    """
    if fitted is None:
        return []
    discovery = fitted.discovery
    rows = [_checklist_file(item) for item in discovery.maps]
    warp = discovery.warp
    if warp.status == FOUND and warp.path is not None:
        rows.append(
            ChecklistRow(
                f"Registration: reusing existing warp ({os.path.basename(warp.path)})", FOUND
            )
        )
        rows.append(
            ChecklistRow(
                "To force a fresh registration, remove the folder's registration subfolder.",
                CHECK_NOTE,
            )
        )
    elif warp.status == AMBIGUOUS:
        rows.append(
            ChecklistRow(f"Registration: more than one warp ({_match_names(warp)})", AMBIGUOUS)
        )
    else:
        rows.append(
            ChecklistRow(
                "Registration: no warp in the folder, so registration will run. It requires:",
                CHECK_NOTE,
            )
        )
        rows += [_checklist_file(item) for item in discovery.registration_inputs]
    rows += [
        ChecklistRow(problem.message, CHECK_PROBLEM)
        for problem in fitted.inspection.header_problems
    ]
    return rows


def build_batch_state(
    form_state: FormState, subjects: list[SubjectFiles], fitted: FittedStart | None = None
) -> BatchState:
    """
    Assemble a ``BatchState`` from a form snapshot and the subject list.

    Reuses ``resolve_readout_time`` unchanged, empties the synB0/staging dirs to
    ``None`` when blank, and applies the CLI / output-flag rules through the
    helpers above. The ROI shapes list maps to geometry dicts in list order, with
    no fallback: an empty list builds an empty ``roi_shapes`` (and is a Run
    blocker, see :func:`compute_readiness`).

    On the fitted start point the protocol fields are written exactly as on the
    raw one (early-stage values are inert but still hashed); only run placement
    differs: the fitted inputs (``fitted``'s, see :class:`FittedStart`; none
    without it, as when only the protocol is wanted) are carried, and staging is off because an
    ROI-only run has no raw inputs to stage.
    """
    from_fitted = is_fitted(form_state)
    readout_time = resolve_readout_time(
        form_state.readout_auto,
        form_state.readout_raw,
        DEFAULT_READOUT_TIME,
    )

    cli = form_state.cli_options
    batch_config = BatchConfig(
        run_denoising=form_state.run_denoising,
        dwidenoise_options=_collect_cli_options(cli.get("dwidenoise", {})),
        run_degibbs=form_state.run_degibbs,
        mrdegibbs_options=_collect_cli_options(cli.get("mrdegibbs", {})),
        pe_direction=form_state.pe_direction,
        auto_pe_direction=form_state.auto_pe_direction,
        readout_time=readout_time,
        rpe_scheme=form_state.rpe_scheme,
        dwifslpreproc_options=_collect_cli_options(cli.get("dwifslpreproc", {})),
        dwi2tensor_options=_collect_cli_options(cli.get("dwi2tensor", {})),
        tensor2metric_options=_collect_cli_options(cli.get("tensor2metric", {})),
        use_synb0=form_state.use_synb0,
        synb0_output_dir=form_state.synb0_output_dir_raw or None,
        synb0_eddy_options=_collect_cli_options(cli.get("synb0_eddy", {})),
        flirt_options=_collect_cli_options(cli.get("flirt", {})),
        fnirt_options=_collect_cli_options(cli.get("fnirt", {})),
        roi_shapes=[shape.geometry for shape in form_state.roi_shapes],
        fa_threshold=form_state.fa_threshold,
        alps_method=form_state.alps_method,
        adaptive_roi_placement=form_state.adaptive_roi_placement,
        adaptive_search=AdaptiveSearchConfig(
            search_x=form_state.search_x,
            search_y=form_state.search_y,
            search_z=form_state.search_z,
            max_pair_y_offset=form_state.max_pair_y_offset,
            max_pair_z_offset=form_state.max_pair_z_offset,
        ),
        output_dir=form_state.output_dir,
        output_config=collect_output_config(form_state.output_flags),
        staging_enabled=form_state.staging_enabled and not from_fitted,
        staging_dir=form_state.staging_dir_raw or None,
        start_from=form_state.start_from,
        fitted_inputs=dict(fitted.inputs) if from_fitted and fitted is not None else {},
    )

    return BatchState(config=batch_config, subjects=list(subjects))


def preflight_query(
    form_state: FormState, fitted: FittedStart | None = None
) -> tuple[bool, str, bool]:
    """
    The arguments for the engine's ``preflight``: route, start point, warp reuse.

    An ROI-only run never takes the synB0 route, and needs ``dwi2mask`` unless
    the folder brings a warp. Until a folder is chosen the warp is assumed
    absent, so the strip never under-reports what the run may need.
    """
    if not is_fitted(form_state):
        return (form_state.use_synb0, START_FROM_RAW, False)
    return (False, START_FROM_FITTED, fitted is not None and fitted.inspection.reuses_warp)


def _ready_text(subject_count: int, roi_only: bool) -> str:
    noun = "subject" if subject_count == 1 else "subjects"
    return f"Ready to run {subject_count} {noun}" + (" (ROI-only)" if roi_only else "")


def compute_readiness(
    form_state: FormState,
    subjects: list[SubjectFiles],
    missing_tools: Sequence[str] = (),
    fitted: FittedStart | None = None,
) -> Readiness:
    """
    Reproduce today's Run-button enable/disable decision, as structured flags.

    The five form conditions match ``_update_run_button_state`` exactly: subjects
    present, all subjects valid, output dir set, readout valid (via
    :func:`is_readout_valid`, **not** the coerce-to-default resolver), and — in
    synB0 mode only — the synB0 output dir set. Computed independently of
    ``validate_runnable`` (which is first-failure-wins and cannot yield the
    per-condition flags); the two agree by construction.

    A seventh, ``reverse_pe_available``, holds unless the ``pair`` RPE scheme is
    selected on the standard route and a subject has no reverse-PE image (the
    engine's :func:`subjects_missing_reverse_pe`, so GUI and CLI cannot disagree).

    ``missing_tools`` is the sixth condition and the only one that is not a form
    value: the external commands the engine's ``preflight`` could not find. It is
    passed *in* rather than looked up here — this module stays pure, so the PATH
    probe (and its caching) belongs to the adapter. The empty default means every
    existing caller keeps today's behaviour.

    ``has_roi_shapes`` is the eighth: the ROI shapes list is not empty. There is
    no default-shape fallback (PRD 0025), so an emptied list blocks Run.

    On the fitted start point (PRD 0028) the subject conditions are answered by
    ``fitted``: ``has_subjects`` is "a fitted-maps folder is chosen" and
    ``all_subjects_valid`` is "its inspection passed". ``subjects`` is not read:
    raw subjects left in the hidden list are not the run's input. The readout,
    reverse-PE and synB0 conditions belong to stages that will not run and always
    hold; ``output_dir_allowed`` is the one condition only this start point has.
    """
    has_output_dir = bool(form_state.output_dir)
    tools_available = not missing_tools
    has_roi_shapes = len(form_state.roi_shapes) > 0

    if is_fitted(form_state):
        has_subjects = fitted is not None
        all_subjects_valid = fitted is not None and fitted.ok
        readout_valid = synb0_dir_valid = reverse_pe_available = True
        output_dir_allowed = not (fitted is not None and fitted.output_refused)
        subject_count = 1
    else:
        has_subjects = len(subjects) > 0
        all_subjects_valid = all(s.is_valid for s in subjects) if has_subjects else False
        readout_valid = is_readout_valid(form_state.readout_auto, form_state.readout_raw)
        synb0_dir_valid = bool(form_state.synb0_output_dir_raw) if form_state.use_synb0 else True
        reverse_pe_available = not subjects_missing_reverse_pe(
            subjects, form_state.rpe_scheme, form_state.use_synb0
        )
        output_dir_allowed = True
        subject_count = len(subjects)

    can_run = (
        has_subjects
        and all_subjects_valid
        and has_output_dir
        and readout_valid
        and synb0_dir_valid
        and tools_available
        and reverse_pe_available
        and has_roi_shapes
        and output_dir_allowed
    )

    return Readiness(
        can_run=can_run,
        has_subjects=has_subjects,
        all_subjects_valid=all_subjects_valid,
        has_output_dir=has_output_dir,
        readout_valid=readout_valid,
        synb0_dir_valid=synb0_dir_valid,
        tools_available=tools_available,
        reverse_pe_available=reverse_pe_available,
        has_roi_shapes=has_roi_shapes,
        output_dir_allowed=output_dir_allowed,
        ready_text=_ready_text(subject_count, is_fitted(form_state)) if can_run else "",
    )


def _fitted_file_blockers(fitted: FittedStart) -> list[Blocker]:
    """One Data Input row per file or header that rules the fitted-maps folder out."""
    discovery = fitted.discovery

    def row(item: FittedFile, note: str = "") -> list[Blocker]:
        if item.status == MISSING:
            text = f"Fitted-maps folder is missing {item.pattern}{note}"
        elif item.status == AMBIGUOUS:
            text = f"Fitted-maps folder has more than one {item.pattern}: {_match_names(item)}"
        else:
            return []
        return [Blocker(text, NAV_DATA_INPUT)]

    blockers: list[Blocker] = []
    for item in discovery.maps:
        blockers += row(item)
    # A missing warp is not a blocker: the run registers instead, from the
    # files in registration_inputs. More than one warp is.
    if discovery.warp.status == AMBIGUOUS:
        blockers += row(discovery.warp)
    for item in discovery.registration_inputs:
        blockers += row(item, " (needed to register: the folder has no warp to reuse)")
    blockers += [Blocker(p.message, NAV_DATA_INPUT) for p in fitted.inspection.header_problems]
    return blockers


def compute_blockers(
    form_state: FormState,
    subjects: list[SubjectFiles],
    missing_tools: Sequence[str] = (),
    fitted: FittedStart | None = None,
) -> list[Blocker]:
    """
    The outstanding requirements to run, as ordered, clickable to-do rows.

    One :class:`Blocker` per unmet condition, in nav-flow order (Data Input
    items, then synB0, then ROI Placement, then the environment); an empty list
    means :attr:`Readiness.can_run` is ``True``. This is the strip's *only*
    wording home — the Qt adapter renders the rows and routes clicks by
    ``target`` but supplies no text.

    The two subject conditions collapse to a single adaptive row: no subjects ->
    "No subjects added"; some present but invalid -> "N subject(s) are invalid".
    They never both appear (with zero subjects the validity row would be noise).
    The synB0 row is emitted only in synB0 mode, matching
    :func:`compute_readiness`.

    ``missing_tools`` (see :func:`compute_readiness`) yields the last row, and
    the only one targeting :data:`NAV_NONE`: it is sorted last because it is the
    one the user must leave the app to fix, and it collapses to a single row
    however many commands are absent — an uninstalled FSL would otherwise fill
    the strip with eight identical-looking lines.

    On the fitted start point (PRD 0028) the Data Input rows are instead one per
    missing or ambiguous file and per failed header check of the fitted-maps
    folder (``fitted``, see :func:`compute_readiness`), then the output folder;
    the rows for stages that will not run are never emitted.
    """
    blockers: list[Blocker] = []

    if is_fitted(form_state):
        if fitted is None:
            blockers.append(Blocker("Fitted-maps folder not chosen", NAV_DATA_INPUT))
        else:
            blockers += _fitted_file_blockers(fitted)
        if not form_state.output_dir:
            blockers.append(Blocker("Output folder not set", NAV_DATA_INPUT))
        elif fitted is not None and fitted.output_refused:
            blockers.append(
                Blocker(
                    "Output folder is the fitted-maps folder or its parent: choose one elsewhere",
                    NAV_DATA_INPUT,
                )
            )
        return blockers + _shared_blockers(form_state, missing_tools)

    if not subjects:
        blockers.append(Blocker("No subjects added", NAV_DATA_INPUT))
    else:
        invalid = sum(1 for s in subjects if not s.is_valid)
        if invalid:
            phrase = "subject is" if invalid == 1 else "subjects are"
            blockers.append(Blocker(f"{invalid} {phrase} invalid", NAV_DATA_INPUT))

    if not is_readout_valid(form_state.readout_auto, form_state.readout_raw):
        blockers.append(Blocker("Readout time is invalid", NAV_DATA_INPUT))

    no_rpe = len(subjects_missing_reverse_pe(subjects, form_state.rpe_scheme, form_state.use_synb0))
    if no_rpe:
        phrase = "subject has" if no_rpe == 1 else "subjects have"
        blockers.append(
            Blocker(f"{no_rpe} {phrase} no reverse PE image (RPE scheme 'pair')", NAV_DATA_INPUT)
        )

    if not form_state.output_dir:
        blockers.append(Blocker("Output folder not set", NAV_DATA_INPUT))

    if form_state.use_synb0 and not form_state.synb0_output_dir_raw:
        blockers.append(Blocker("synB0 output folder not set", NAV_SYNB0))

    return blockers + _shared_blockers(form_state, missing_tools)


def _shared_blockers(form_state: FormState, missing_tools: Sequence[str]) -> list[Blocker]:
    """The rows both start points end with: ROI Placement, then the environment."""
    blockers: list[Blocker] = []
    if not form_state.roi_shapes:
        blockers.append(Blocker("Add at least one ROI shape", NAV_ROI))
    if missing_tools:
        names = ", ".join(missing_tools)
        blockers.append(Blocker(f"Not on PATH: {names} — install MRtrix3/FSL", NAV_NONE))
    return blockers
