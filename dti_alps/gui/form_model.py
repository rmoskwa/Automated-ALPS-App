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
``processing.constants``, ``processing.results_layout``, the roles and plain-data
results of ``processing.fitted_maps``, the toolkit-free ``gui.config`` constants and
``dataclasses`` — never ``tkinter`` or ``PySide6``.
"""

import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from ..processing.constants import (
    DEFAULT_ALPS_METHOD,
    DEFAULT_PE_DIRECTION,
    DEFAULT_READOUT_TIME,
    DEFAULT_ROI_METHOD,
    DEFAULT_RPE_SCHEME,
    DEFAULT_TENSOR_ORDER,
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
    BRAIN_MASK,
    DEFAULT_PATTERNS,
    FOUND,
    MISSING,
    OPTIONAL_ROLES,
    ROLES,
    WARP,
    FittedDiscovery,
    FittedInputsInspection,
    map_roles,
    run_roles,
)
from ..processing.results_layout import DEFAULT_SPHERE_RADIUS, METHOD_BOTH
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
class FittedRow:
    """
    One fitted-input row of Data Input: a role and the file chosen for it.

    ``picked`` records where ``path`` came from: True when the user picked the
    file by hand, False when discovery filled it from the fitted-maps folder
    (or nothing has). ``matches`` is every file the last discovery found for
    the role when that was more than one; the path is then empty, because an
    ambiguous role is never settled by taking the first match.
    """

    role: str
    path: str = ""
    picked: bool = False
    matches: tuple[str, ...] = ()


#: The rows of an untouched form: one per role, in ``ROLES`` order, all empty.
EMPTY_FITTED_ROWS: tuple[FittedRow, ...] = tuple(FittedRow(role) for role in ROLES)


def _with_row(rows: tuple[FittedRow, ...], new: FittedRow) -> tuple[FittedRow, ...]:
    return tuple(new if row.role == new.role else row for row in rows)


def pick_fitted_file(rows: tuple[FittedRow, ...], role: str, path: str) -> tuple[FittedRow, ...]:
    """``rows`` with ``role`` set to a file the user picked by hand."""
    return _with_row(rows, FittedRow(role, path, picked=True))


def clear_fitted_row(rows: tuple[FittedRow, ...], role: str) -> tuple[FittedRow, ...]:
    """``rows`` with ``role`` emptied, so the next discovery may fill it again."""
    return _with_row(rows, FittedRow(role))


def merge_discovery(
    rows: tuple[FittedRow, ...],
    discovery: FittedDiscovery | None,
    roles: Collection[str] | None = None,
) -> tuple[FittedRow, ...]:
    """
    ``rows`` after discovery searched the fitted-maps folder (PRD 0030 decision 9).

    Rows picked by hand win: they are returned unchanged. Every other row takes
    what ``discovery`` reports for its role: the path when found, nothing when
    missing, and nothing plus the matches when ambiguous. A role ``discovery``
    did not look for keeps its row. ``None`` means there is no folder to
    search, which empties every row not picked by hand.

    ``roles`` narrows the merge to those roles, every other row kept as it is:
    an edit to one role's name pattern is a new search for that role alone.
    """
    looked_for = {item.role: item for item in discovery.files} if discovery else {}

    def merged(row: FittedRow) -> FittedRow:
        if row.picked or (roles is not None and row.role not in roles):
            return row
        if discovery is None:
            return FittedRow(row.role)
        item = looked_for.get(row.role)
        if item is None:
            return row
        matches = item.matches if item.status == AMBIGUOUS else ()
        return FittedRow(row.role, item.path or "", matches=matches)

    return tuple(merged(row) for row in rows)


def with_fitted_pattern(patterns: Mapping[str, str], role: str, text: str) -> dict[str, str]:
    """
    ``patterns`` with ``role``'s name pattern set to what the user typed.

    A blanked field goes back to the role's default: an empty glob would match
    the fitted-maps folder itself.
    """
    return {**patterns, role: text.strip() or DEFAULT_PATTERNS[role]}


def changed_pattern_roles(before: Mapping[str, str], after: Mapping[str, str]) -> tuple[str, ...]:
    """
    The roles whose name pattern differs between ``before`` and ``after``, in order.

    These are the roles discovery searches for again (``merge_discovery``'s
    ``roles``): one for an edit, each customised one for a reset.
    """
    return tuple(role for role in ROLES if before[role] != after[role])


def custom_fitted_patterns(patterns: Mapping[str, str]) -> dict[str, str]:
    """
    The name patterns worth remembering: those that differ from their default.

    A default is never stored, so a role the user has not customised follows
    the engine's default if that ever changes.
    """
    return {
        role: patterns[role]
        for role in ROLES
        if patterns.get(role, DEFAULT_PATTERNS[role]) != DEFAULT_PATTERNS[role]
    }


def remembered_fitted_patterns(saved: Mapping[str, object]) -> dict[str, str]:
    """
    The name patterns a launch starts with: the defaults, overlaid with ``saved``.

    ``saved`` is whatever the settings store handed back, so anything in it
    that is not a non-blank pattern for a known role is ignored.
    """
    patterns = dict(DEFAULT_PATTERNS)
    for role in ROLES:
        value = saved.get(role)
        if isinstance(value, str) and value.strip():
            patterns[role] = value.strip()
    return patterns


@dataclass(frozen=True)
class FittedFolder:
    """
    One listed fitted-maps folder, one subject, with the engine's last check of it.

    Passed *in* like :class:`FittedStart`: the adapter asks the engine and this
    module stays pure. ``discovery`` is
    :func:`~dti_alps.processing.fitted_maps.discover_fitted_inputs` for the
    folder, looking for every role under the form's name patterns, and
    ``inspection`` is
    :func:`~dti_alps.processing.fitted_maps.inspect_fitted_inputs` for
    :func:`fitted_folder_inputs` of that discovery.
    """

    path: str
    discovery: FittedDiscovery
    inspection: FittedInputsInspection = field(default_factory=FittedInputsInspection)


def rows_for_folders(
    rows: tuple[FittedRow, ...],
    folders: Sequence[FittedFolder],
    roles: Collection[str] | None = None,
) -> tuple[FittedRow, ...]:
    """
    ``rows`` after the folder list, or the check of it, changed.

    The rows show the first listed folder: :func:`merge_discovery` with its
    discovery, or with none when the list is empty, which leaves only the rows
    picked by hand. ``roles`` is ``merge_discovery``'s.
    """
    return merge_discovery(rows, folders[0].discovery if folders else None, roles)


def remove_fitted_folders(
    folders: Sequence[FittedFolder], positions: Collection[int]
) -> tuple[FittedFolder, ...]:
    """``folders`` without the ones at the list ``positions``."""
    return tuple(folder for at, folder in enumerate(folders) if at not in positions)


@dataclass(frozen=True)
class FittedStart:
    """
    The engine's answers about the fitted inputs of an ROI-only run.

    Like ``missing_tools`` these are passed *in*: both read the filesystem, so
    the adapter asks the engine and this module stays pure. ``inspection`` is
    :func:`~dti_alps.processing.fitted_maps.inspect_fitted_inputs` for
    :func:`fitted_inputs`, and ``output_refused`` says whether
    :func:`~dti_alps.processing.fitted_maps.output_enters_fitted_inputs` named
    a directory for the form's output folder. The default is "nothing wrong
    found", as an empty ``missing_tools`` is.
    """

    inspection: FittedInputsInspection = field(default_factory=FittedInputsInspection)
    output_refused: bool = False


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
    # ROI-only: its subjects are :func:`fitted_subjects`, named by ``id_depth``,
    # its input is theirs, and every
    # early-stage field above is inert (kept, written to the protocol, never a
    # Run blocker).
    start_from: str = START_FROM_RAW
    # The list of fitted-maps folders (PRD 0031), one subject each, in the
    # order added. With two or more, each folder's own discovery is its
    # subject's fitted inputs and no row is picked by hand; with at most one,
    # the rows are the run's input, as in PRD 0030. The rows show the first
    # folder (:func:`rows_for_folders`).
    fitted_folders: tuple[FittedFolder, ...] = ()
    fitted_rows: tuple[FittedRow, ...] = EMPTY_FITTED_ROWS
    # The list position of the folder the role table shows while two or more
    # are listed, as the user left it (:func:`shown_fitted_folder` keeps it in
    # range). Ignored with at most one.
    selected_fitted_folder: int = 0
    # Warp reuse (PRD 0031 decision 7): the one choice, for the whole run, of
    # reading the warp (and brain mask) from the fitted inputs instead of
    # registering. Run placement, off on every launch: never saved, never in a
    # protocol file.
    reuse_warp: bool = False
    # The fitted tensor's component order ("mrtrix" or "fsl"): what the data
    # is, so part of the protocol. Inert on the raw start point.
    tensor_order: str = DEFAULT_TENSOR_ORDER
    # Each role's name pattern (PRD 0030 decision 2), the glob discovery looks
    # for it under. A user preference: never part of the run or the protocol.
    fitted_patterns: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_PATTERNS))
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


def _fitted_row(form_state: FormState, role: str) -> FittedRow:
    return next(row for row in form_state.fitted_rows if row.role == role)


def read_fitted_roles(form_state: FormState) -> tuple[str, ...]:
    """
    The roles the run reads, in order.

    The engine's rule (:func:`~dti_alps.processing.fitted_maps.run_roles`),
    asked with the form's ALPS method and its warp-reuse choice. What the warp
    row holds does not come into it.
    """
    return run_roles(form_state.alps_method, form_state.reuse_warp)


def visible_fitted_roles(form_state: FormState) -> tuple[str, ...]:
    """
    The roles whose rows Data Input shows, in order.

    The maps the form's ALPS method reads, then every registration row: the
    warp, the brain mask and the preprocessed DWI and gradients. The
    registration rows stay put whichever way warp reuse goes, so toggling it
    never adds or removes a row; the ones the run does not
    read (:func:`read_fitted_roles`) are drawn as :data:`NOT_READ`.
    """
    maps = map_roles(form_state.alps_method)
    every_map = map_roles(METHOD_BOTH)
    return tuple(role for role in ROLES if role in maps or role not in every_map)


def fitted_inputs(form_state: FormState) -> dict[str, str]:
    """
    The fitted inputs the rows give: role -> path, from the rows the run reads.

    A row the run does not read keeps its path for the session but is not the
    run's input, so its directory is not held against the output folder either.
    """
    paths = {role: _fitted_row(form_state, role).path for role in read_fitted_roles(form_state)}
    return {role: path for role, path in paths.items() if path}


def fitted_folder_inputs(form_state: FormState, discovery: FittedDiscovery) -> dict[str, str]:
    """
    The fitted inputs a listed folder gives: role -> path, for each role the
    run reads that ``discovery`` found exactly once.

    The twin of :func:`fitted_inputs` for a folder that has no rows of its own.
    """
    found = discovery.paths
    return {role: found[role] for role in read_fitted_roles(form_state) if role in found}


def has_several_folders(form_state: FormState) -> bool:
    """True when the folder list, not the rows, is the run's input: two or more folders."""
    return len(form_state.fitted_folders) >= 2


def can_pick_fitted_by_hand(form_state: FormState) -> bool:
    """
    Whether each row's Browse and Clear are enabled: only with at most one folder.

    No folder is adjusted on its own (PRD 0031 decision 10), so the rows are
    read-only while the list holds two or more.
    """
    return not has_several_folders(form_state)


@dataclass(frozen=True)
class FittedFolderAdd:
    """
    What :func:`add_fitted_folders` decided: the folders to add to the list, in
    order, or why none is (``refusal``, worded for the user). Both are empty
    when every folder picked is already listed.
    """

    paths: tuple[str, ...] = ()
    refusal: str = ""


def add_fitted_folders(form_state: FormState, picked: Sequence[str]) -> FittedFolderAdd:
    """
    Decide an Add of the ``picked`` folders (the engine's
    :func:`~dti_alps.processing.fitted_maps.expand_fitted_folders`).

    A folder already listed, or picked twice, is ignored. The rest are refused
    together when they would make the list two or more while any row is picked
    by hand: a hand-picked file belongs to one subject and cannot be applied to
    another folder (PRD 0031 decision 10).
    """
    listed = {os.path.normpath(folder.path) for folder in form_state.fitted_folders}
    new = tuple(
        path for path in dict.fromkeys(os.path.normpath(p) for p in picked) if path not in listed
    )
    by_hand = [ROLE_LABELS[row.role] for row in form_state.fitted_rows if row.picked]
    if new and by_hand and len(listed) + len(new) >= 2:
        return FittedFolderAdd(
            refusal=(
                "A file picked by hand can't be applied to other folders. Clear every "
                f"row picked by hand ({', '.join(by_hand)}), then add the folder again."
            )
        )
    return FittedFolderAdd(paths=new)


def fitted_subjects(form_state: FormState) -> list[SubjectFiles]:
    """
    The subject list of an ROI-only run.

    The twin of the discovered subject list on the raw start point, so the
    adapter hands one list to every function here whichever start point is
    chosen. A subject carries no DWI: its inputs are its own fitted inputs
    (PRD 0031 decision 4), which the engine's inspection answers for.

    With two or more folders listed, one subject per folder, issue or not
    (nothing is skipped): the folder named by the ID-depth rule, carrying
    :func:`fitted_folder_inputs`. Otherwise the rows give the one subject, or
    none: :func:`fitted_inputs`, named by the directory the FA file is in,
    through the same rule (PRD 0030 decision 8).
    """
    if has_several_folders(form_state):
        return [
            SubjectFiles(
                folder_path=folder.path,
                subject_id=subject_id_from_path(folder.path, form_state.id_depth),
                fitted_inputs=fitted_folder_inputs(form_state, folder.discovery),
            )
            for folder in form_state.fitted_folders
        ]
    fa_path = _fitted_row(form_state, "FA").path
    if not fa_path:
        return []
    folder = os.path.dirname(fa_path)
    return [
        SubjectFiles(
            folder_path=folder,
            subject_id=subject_id_from_path(folder, form_state.id_depth),
            fitted_inputs=fitted_inputs(form_state),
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


# The row statuses the engine's discovery has no word for: a failed header
# check, a row that is empty without holding the run up, and a row that is
# shown but that the run does not read.
CHECK_PROBLEM = "problem"
CHECK_NOTE = "note"
NOT_READ = "not_read"

#: What each role's row is called on Data Input and in the readiness strip.
ROLE_LABELS: dict[str, str] = {
    "FA": "FA map",
    "tensor": "Tensor",
    "V1": "V1 map",
    "L2": "L2 map",
    "L3": "L3 map",
    "V2": "V2 map",
    "V3": "V3 map",
    WARP: "Registration warp",
    BRAIN_MASK: "Brain mask",
    "dwi_preproc": "Preprocessed diffusion data",
    "bvecs_preproc": "Preprocessed bvecs",
    "bvals_preproc": "Preprocessed bvals",
}


@dataclass(frozen=True)
class FittedRowView:
    """
    One visible fitted-input row of Data Input, ready to draw.

    ``status`` is the engine's ``FOUND``, ``MISSING`` or ``AMBIGUOUS``, or
    :data:`CHECK_PROBLEM`, :data:`CHECK_NOTE` or :data:`NOT_READ`. The adapter
    picks the marker and colour from it, and greys a ``NOT_READ`` row out; the
    wording (``label``, ``detail``) is here.
    """

    role: str
    label: str
    path: str
    status: str
    detail: str = ""


def _match_names(row: FittedRow) -> str:
    """The file names an ambiguous name pattern matched, for display."""
    return ", ".join(os.path.basename(m) for m in row.matches)


def _not_read_reason(role: str) -> str:
    """Why the run does not read ``role``'s row, in the row's own words."""
    if role in (WARP, BRAIN_MASK):
        return "warp reuse is off"
    return "not needed with warp reuse"


def _shown_rows(
    form_state: FormState, fitted: FittedStart
) -> tuple[tuple[FittedRow, ...], FittedInputsInspection]:
    """
    The rows the role table shows, and the engine's inspection of their files.

    With two or more folders listed, the selected folder's
    (:func:`shown_fitted_folder`): its discovery and its own check. Otherwise
    the form's rows, inspected as ``fitted`` says.
    """
    if has_several_folders(form_state):
        folder = form_state.fitted_folders[shown_fitted_folder(form_state)]
        return _folder_rows(folder), folder.inspection
    return form_state.fitted_rows, fitted.inspection


def _folder_rows(folder: FittedFolder) -> tuple[FittedRow, ...]:
    """The rows a listed folder shows: its discovery, with nothing picked by hand."""
    return merge_discovery(EMPTY_FITTED_ROWS, folder.discovery)


def shown_fitted_folder(form_state: FormState) -> int:
    """
    The list position of the folder the role table shows: the form's
    ``selected_fitted_folder``, kept inside the list (the last folder when the
    selection is past its end).
    """
    last = max(len(form_state.fitted_folders) - 1, 0)
    return min(max(form_state.selected_fitted_folder, 0), last)


def folder_selected_after_remove(form_state: FormState, positions: Collection[int]) -> int:
    """
    The list position to select once the folders at ``positions`` are removed.

    A selected folder that is kept stays selected, at its new position. A
    removed one gives way to the folder that moves up into the first removed
    place, or the new last folder when nothing does.
    """
    removed = set(positions)
    selected = shown_fitted_folder(form_state)
    anchor = selected if selected not in removed else min(removed)
    at = anchor - sum(1 for p in removed if p < anchor)
    left = len(form_state.fitted_folders) - len(removed)
    return min(at, max(left - 1, 0))


def fitted_row_views(
    form_state: FormState, fitted: FittedStart | None = None
) -> list[FittedRowView]:
    """
    The fitted-input rows Data Input shows, in order, each with its status.

    With two or more folders they are the selected folder's (PRD 0031
    decision 9); otherwise the form's own rows.

    A row the run does not read is :data:`NOT_READ`, saying why, whatever it
    holds. Of the others, a row with a file is ``FOUND`` (saying so when it was
    picked by hand), or :data:`CHECK_PROBLEM` with every failed header check of
    that file. An empty row is ``AMBIGUOUS`` with its matches, ``MISSING`` when
    the run requires it (the warp included: its row is read only when it is
    reused), or a :data:`CHECK_NOTE` when the run goes ahead without it, as it
    does without a brain mask.
    """
    rows, inspection = _shown_rows(form_state, fitted or FittedStart())
    return _row_views(form_state, rows, inspection)


def _row_views(
    form_state: FormState, rows: tuple[FittedRow, ...], inspection: FittedInputsInspection
) -> list[FittedRowView]:
    """:func:`fitted_row_views` of the given ``rows`` and the inspection of their files."""
    searched = bool(form_state.fitted_folders)
    read = read_fitted_roles(form_state)
    by_hand = can_pick_fitted_by_hand(form_state)
    by_role = {row.role: row for row in rows}

    def view(role: str) -> FittedRowView:
        row = by_role[role]
        problems = [p.message for p in inspection.header_problems if p.path == row.path]
        if role not in read:
            status, detail = NOT_READ, _not_read_reason(role)
        elif row.path and problems:
            status, detail = CHECK_PROBLEM, "; ".join(problems)
        elif row.path:
            status, detail = FOUND, "picked by hand" if row.picked else ""
        elif row.matches and role == BRAIN_MASK:
            # Does not hold the run up, so it is a note, not a to-do.
            status = CHECK_NOTE
            detail = f"optional: more than one match ({_match_names(row)}), so none is used"
        elif row.matches:
            status = AMBIGUOUS
            fix = "narrow the name pattern" + (" or pick one by hand" if by_hand else "")
            detail = f"more than one match ({_match_names(row)}): {fix}"
        elif role in OPTIONAL_ROLES:
            status, detail = CHECK_NOTE, "optional"
        elif searched:
            status, detail = (
                MISSING,
                f"no {form_state.fitted_patterns[role]} in the folder",
            )
        else:
            status, detail = MISSING, "no file chosen"
        return FittedRowView(role, ROLE_LABELS[role], row.path, status, detail)

    return [view(role) for role in visible_fitted_roles(form_state)]


FOLDER_OK = "OK"


@dataclass(frozen=True)
class FittedFolderView:
    """
    One row of the fitted folder list, ready to draw: Subject ID | Folder | Status.

    ``ok`` is the binary status (PRD 0031 decision 8), which the adapter tints
    amber when False. ``status`` is its wording: :data:`FOLDER_OK`, or a short
    summary of the folder's issues, such as "2 missing, 1 ambiguous, header
    mismatch".
    """

    subject_id: str
    folder: str
    ok: bool
    status: str


def _issue_summary(views: Sequence[FittedRowView]) -> str:
    """
    What is wrong in one folder's role table, in a few words; empty when nothing
    is. Only the rows that hold the run up count: missing, ambiguous and failed
    header checks. A header problem is named, not counted: the table says where.
    """
    statuses = [view.status for view in views]
    parts = [
        f"{statuses.count(status)} {word}"
        for status, word in ((MISSING, "missing"), (AMBIGUOUS, "ambiguous"))
        if status in statuses
    ]
    if CHECK_PROBLEM in statuses:
        parts.append("header mismatch")
    return ", ".join(parts)


def _folder_summary(form_state: FormState, folder: FittedFolder) -> str:
    """:func:`_issue_summary` of a listed folder, judged by the engine's check of it."""
    return _issue_summary(_row_views(form_state, _folder_rows(folder), folder.inspection))


def fitted_folder_views(
    form_state: FormState, fitted: FittedStart | None = None
) -> list[FittedFolderView]:
    """
    The fitted folder list's rows, in list order, each with its status.

    With two or more folders each is judged by the engine's check of it. A
    single folder is judged by the rows, which are then the run's input (a file
    picked by hand included). Either way the summary is of the role table the
    folder shows when selected. It is named as its subject is, or by its own
    path while there is none.
    """
    if has_several_folders(form_state):
        summaries = [_folder_summary(form_state, f) for f in form_state.fitted_folders]
        ids = [subject.subject_id for subject in fitted_subjects(form_state)]
    else:
        summaries = [_issue_summary(fitted_row_views(form_state, fitted))]
        ids = [
            subject_id_from_path(folder.path, form_state.id_depth)
            for folder in form_state.fitted_folders
        ]
        ids[:1] = [subject.subject_id for subject in fitted_subjects(form_state)] or ids[:1]
    return [
        FittedFolderView(subject_id, folder.path, not summary, summary or FOLDER_OK)
        for subject_id, folder, summary in zip(ids, form_state.fitted_folders, summaries)
    ]


@dataclass(frozen=True)
class MatchCounter:
    """
    The N/M counter beside one role's name pattern: in ``matched`` of the
    ``folders`` listed, the pattern matches exactly one file.
    """

    role: str
    matched: int
    folders: int

    @property
    def text(self) -> str:
        return f"{self.matched}/{self.folders}"

    @property
    def incomplete(self) -> bool:
        """True when the pattern misses in some folder: the counter needs attention."""
        return self.matched < self.folders


def fitted_match_counters(form_state: FormState) -> dict[str, MatchCounter]:
    """The N/M counter of each name pattern, by role (PRD 0031 decision 13)."""
    folders = form_state.fitted_folders
    if not has_several_folders(form_state):
        return {}
    return {
        role: MatchCounter(
            role,
            sum(1 for folder in folders if role in folder.discovery.paths),
            len(folders),
        )
        for role in read_fitted_roles(form_state)
    }


def folder_selected_after_add(form_state: FormState, fitted: FittedStart | None = None) -> int:
    """
    The list position to select once an Add is checked: the first folder with
    an issue, so the user lands on it, else the first (PRD 0031 decision 9).
    """
    views = fitted_folder_views(form_state, fitted)
    return next((at for at, view in enumerate(views) if not view.ok), 0)


def build_batch_state(form_state: FormState, subjects: list[SubjectFiles]) -> BatchState:
    """
    Assemble a ``BatchState`` from a form snapshot and the subject list.

    Reuses ``resolve_readout_time`` unchanged, empties the synB0/staging dirs to
    ``None`` when blank, and applies the CLI / output-flag rules through the
    helpers above. The ROI shapes list maps to geometry dicts in list order, with
    no fallback: an empty list builds an empty ``roi_shapes`` (and is a Run
    blocker, see :func:`compute_readiness`).

    On the fitted start point the protocol fields are written exactly as on the
    raw one (early-stage values are inert but still hashed); only run placement
    differs: staging is off because an ROI-only run has no raw inputs to stage.
    The fitted inputs are not in the configuration: each subject carries its
    own (:func:`fitted_subjects`).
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
        tensor_order=form_state.tensor_order,
    )

    return BatchState(config=batch_config, subjects=list(subjects))


def preflight_query(form_state: FormState) -> tuple[bool, str, bool]:
    """
    The arguments for the engine's ``preflight``: route, start point, warp reuse.

    An ROI-only run never takes the synB0 route, and needs ``dwi2mask`` unless
    the warp is reused: the form's warp-reuse choice, whatever its rows hold.
    """
    if not is_fitted(form_state):
        return (form_state.use_synb0, START_FROM_RAW, False)
    return (False, START_FROM_FITTED, form_state.reuse_warp)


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

    On the fitted start point (PRD 0028, PRD 0030) the subject conditions are
    answered by the fitted-input rows and ``fitted`` (see :class:`FittedStart`):
    ``has_subjects`` is "the FA row holds a file", which is what names the
    subject, and ``all_subjects_valid`` is "no row holds the run up", exactly
    the rows :func:`compute_blockers` lists. ``subjects`` is not read:
    raw subjects left in the hidden list are not the run's input. The readout,
    reverse-PE and synB0 conditions belong to stages that will not run and always
    hold; ``output_dir_allowed`` is the one condition only this start point has.
    """
    has_output_dir = bool(form_state.output_dir)
    tools_available = not missing_tools
    has_roi_shapes = len(form_state.roi_shapes) > 0

    if is_fitted(form_state):
        fitted = fitted or FittedStart()
        subject_count = len(fitted_subjects(form_state))
        has_subjects = subject_count > 0
        all_subjects_valid = not _fitted_input_blockers(form_state, fitted)
        readout_valid = synb0_dir_valid = reverse_pe_available = True
        output_dir_allowed = not fitted.output_refused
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


def _fitted_input_blockers(form_state: FormState, fitted: FittedStart) -> list[Blocker]:
    """
    The Data Input rows of the fitted inputs that hold the run up.

    Every required role with no file collapses to the one row "Missing fitted
    inputs", like "No subjects added": the table on the page says which. Named
    on their own are a warp that is to be reused and is not there (turning warp
    reuse off is the other way out), any role but the brain mask whose name
    pattern matched more than one (a warp is never guessed at), and each failed
    header check.

    With two or more folders listed, every folder issue collapses into the one
    row "N folders have issues" instead (PRD 0031 decision 12): the folder list
    on the page says which.
    """
    if has_several_folders(form_state):
        issues = sum(bool(_folder_summary(form_state, f)) for f in form_state.fitted_folders)
        if not issues:
            return []
        phrase = "folder has" if issues == 1 else "folders have"
        return [Blocker(f"{issues} {phrase} issues", NAV_DATA_INPUT)]
    rows = [_fitted_row(form_state, role) for role in read_fitted_roles(form_state)]
    blockers: list[Blocker] = []
    missing = False
    for row in rows:
        if row.path:
            continue
        if row.matches and row.role != BRAIN_MASK:
            label = ROLE_LABELS[row.role]
            text = f"{label}: more than one match ({_match_names(row)}); pick one by hand"
            blockers.append(Blocker(text, NAV_DATA_INPUT))
        elif row.role == WARP:
            blockers.append(Blocker("No registration warp to reuse", NAV_DATA_INPUT))
        elif row.role not in OPTIONAL_ROLES:
            missing = True
    if missing:
        blockers.insert(0, Blocker("Missing fitted inputs", NAV_DATA_INPUT))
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

    On the fitted start point (PRD 0028, PRD 0030) the Data Input rows are
    instead one per fitted-input role that is missing or ambiguous and per
    failed header check (``fitted``, see :func:`compute_readiness`), then the
    output folder; the rows for stages that will not run are never emitted.
    """
    blockers: list[Blocker] = []

    if is_fitted(form_state):
        fitted = fitted or FittedStart()
        blockers += _fitted_input_blockers(form_state, fitted)
        if not form_state.output_dir:
            blockers.append(Blocker("Output folder not set", NAV_DATA_INPUT))
        elif fitted.output_refused:
            blockers.append(
                Blocker(
                    "Output folder would put results into a folder holding fitted inputs: "
                    "choose one elsewhere",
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
