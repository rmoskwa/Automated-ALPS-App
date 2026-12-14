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
``processing.constants``, ``processing.results_layout`` and ``dataclasses`` — never
``tkinter`` or ``PySide6``.
"""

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
    AdaptiveSearchConfig,
)
from ..processing.discovery import SubjectFiles, subjects_missing_reverse_pe
from ..processing.results_layout import DEFAULT_SPHERE_RADIUS
from ..processing.state import BatchConfig, BatchState, OutputConfig
from ..processing.validators import is_readout_valid, resolve_readout_time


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


# Semantic navigation targets for a blocker row — the on-disk page ids the Qt
# adapter already registers (``_register_page``), so ``compute_blockers`` names
# *where* to send the user without importing a widget or a nav method. The
# adapter maps each token to the matching ``_show_*`` call.
NAV_DATA_INPUT = "data"
NAV_SYNB0 = "synb0"
NAV_ROI = "roi"
NAV_OUTPUT_SETUP = "output_setup"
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


def build_batch_state(form_state: FormState, subjects: list[SubjectFiles]) -> BatchState:
    """
    Assemble a ``BatchState`` from a form snapshot and the subject list.

    Reuses ``resolve_readout_time`` unchanged, empties the synB0/staging dirs to
    ``None`` when blank, and applies the CLI / output-flag rules through the
    helpers above. The ROI shapes list maps to geometry dicts in list order, with
    no fallback: an empty list builds an empty ``roi_shapes`` (and is a Run
    blocker, see :func:`compute_readiness`).
    """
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
        staging_enabled=form_state.staging_enabled,
        staging_dir=form_state.staging_dir_raw or None,
    )

    return BatchState(config=batch_config, subjects=list(subjects))


def compute_readiness(
    form_state: FormState,
    subjects: list[SubjectFiles],
    missing_tools: Sequence[str] = (),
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
    """
    has_subjects = len(subjects) > 0
    all_subjects_valid = all(s.is_valid for s in subjects) if has_subjects else False
    has_output_dir = bool(form_state.output_dir)
    readout_valid = is_readout_valid(form_state.readout_auto, form_state.readout_raw)
    synb0_dir_valid = bool(form_state.synb0_output_dir_raw) if form_state.use_synb0 else True
    tools_available = not missing_tools
    reverse_pe_available = not subjects_missing_reverse_pe(
        subjects, form_state.rpe_scheme, form_state.use_synb0
    )
    has_roi_shapes = len(form_state.roi_shapes) > 0

    can_run = (
        has_subjects
        and all_subjects_valid
        and has_output_dir
        and readout_valid
        and synb0_dir_valid
        and tools_available
        and reverse_pe_available
        and has_roi_shapes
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
    )


def compute_blockers(
    form_state: FormState,
    subjects: list[SubjectFiles],
    missing_tools: Sequence[str] = (),
) -> list[Blocker]:
    """
    The outstanding requirements to run, as ordered, clickable to-do rows.

    One :class:`Blocker` per unmet condition, in nav-flow order (Data Input
    items, then synB0, then ROI Placement, then Output Setup, then the environment); an empty list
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
    """
    blockers: list[Blocker] = []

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

    if form_state.use_synb0 and not form_state.synb0_output_dir_raw:
        blockers.append(Blocker("synB0 output folder not set", NAV_SYNB0))

    if not form_state.roi_shapes:
        blockers.append(Blocker("Add at least one ROI shape", NAV_ROI))

    if not form_state.output_dir:
        blockers.append(Blocker("Output folder not set", NAV_OUTPUT_SETUP))

    if missing_tools:
        names = ", ".join(missing_tools)
        blockers.append(Blocker(f"Not on PATH: {names} — install MRtrix3/FSL", NAV_NONE))

    return blockers
