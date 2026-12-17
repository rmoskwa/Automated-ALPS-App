"""
Main application window for DTI-ALPS Processing Tool (PySide6 adapter).

The main window is a ``QMainWindow`` adapter over the **unchanged** tk-free
models (the Tk port, PRD 0013): it reads Qt widgets into a
:class:`~dti_alps.gui.form_model.FormState` and delegates to ``form_model``
(``build_batch_state`` / ``compute_readiness``) on the input side, and drains the
worker's typed :class:`~dti_alps.processing.messages.WorkerMessage` stream through
:class:`~dti_alps.gui.result_model.ResultModel` on the output side. No
input/output/science logic lives here.

Threading: a ``QTimer`` drains the same ``queue.Queue`` the workers write to, so
``processing/`` stays Qt-free (the headless core, CLI reanalysis, and batch paths
never import PySide6).

Two behavior differences from the former Tk window are deliberate (PRD 0013,
Scope): the sidebar stage buttons do not recolor during a run (status coloring
dropped, Decision 6), and there is a working Cancel button (Decision 7).
"""

import html
import os
import queue
import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QPainter, QPaintEvent, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..processing.discovery import (
    DEFAULT_ID_DEPTH,
    SubjectFiles,
    SubjectIdCollisionError,
    assign_subject_ids,
    check_unique_subject_ids,
    discover_with_subdir_fallback,
    new_unique_runs,
)
from ..processing.fitted_maps import (
    AMBIGUOUS,
    DEFAULT_PATTERNS,
    FOUND,
    MISSING,
    ROLES,
    FittedMapsError,
    check_fitted_subjects,
    discover_fitted_inputs,
    expand_fitted_folders,
    inspect_fitted_inputs,
    map_roles,
    output_enters_fitted_inputs,
)
from ..processing.messages import Log
from ..processing.pipeline import (
    BatchRunner,
    BatchState,
    BatchWorker,
)
from ..processing.report_worker import (
    ReportCancelled,
    ReportComplete,
    ReportError,
    ReportProgress,
    ReportWorker,
)
from ..processing.results_layout import METHOD_BOTH
from ..processing.run_log import LogFileSink, format_log_line
from ..processing.validators import validate_runnable, validate_synb0_output_dir
from . import config
from .form_model import (
    CHECK_NOTE,
    CHECK_PROBLEM,
    DEFAULT_ROI_SHAPES,
    EMPTY_FITTED_ROWS,
    NAV_DATA_INPUT,
    NAV_NONE,
    NAV_ROI,
    NAV_SYNB0,
    NOT_READ,
    ROI_EDITOR_START_SIZES,
    ROLE_LABELS,
    Blocker,
    FittedFolder,
    FittedRow,
    FittedStart,
    FormState,
    OptionState,
    Readiness,
    RoiShape,
    add_fitted_folders,
    build_batch_state,
    can_pick_fitted_by_hand,
    changed_pattern_roles,
    clear_fitted_row,
    collect_output_config,
    compute_blockers,
    compute_readiness,
    fitted_folder_inputs,
    fitted_folder_views,
    fitted_inputs,
    fitted_match_counters,
    fitted_row_views,
    fitted_subjects,
    folder_selected_after_add,
    folder_selected_after_remove,
    has_several_folders,
    hidden_pages,
    is_fitted,
    pick_fitted_file,
    preflight_query,
    remove_fitted_folders,
    rows_for_folders,
    shown_fitted_folder,
    with_fitted_pattern,
)
from .pattern_settings import load_fitted_patterns, open_settings, save_fitted_patterns
from .report_model import (
    FolderScan,
    QualityReportModel,
    QualityReportView,
    build_quality_report_view,
)
from .result_model import (
    AppendLog,
    BatchResultsView,
    ResultModel,
    SetRowStatus,
    ShowBatchResults,
)
from .shape_preview import ShapePreviewPanel
from .user_config import UserConfig, get_user_config
from .viewer import ResultsViewerPanel

# One-line QSS for the prominent green Run button — the whole app's only styling
# (PRD 0013, Decision 6). Disabled state greys out via the ``:disabled`` rule.
_RUN_BUTTON_QSS = """
QPushButton {
    background-color: #5cb85c;
    color: white;
    font-weight: bold;
    padding: 8px 20px;
}
QPushButton:hover:enabled { background-color: #4a9f4a; }
QPushButton:disabled { background-color: #cccccc; color: #666666; }
"""

# Readiness-strip palette (Decision: neutral to-do tone, never red — the blank
# first-launch screen is a setup checklist, not an error list). Outstanding rows
# render an amber ``○`` marker with a link-styled, clickable label; the ready
# line is green; the running line is muted grey. All phrasing comes from
# ``form_model.compute_blockers`` — the adapter only supplies colour and markup.
_STRIP_TODO_COLOR = "#b8860b"  # amber — outstanding, not alarming
_STRIP_READY_COLOR = "#4a9f4a"  # green — go
_STRIP_RUNNING_COLOR = "#666666"  # muted — see Console

# The app opens on the raw start point every launch (PRD 0028): the selector is
# never persisted in the user configuration.
_START_FROM_DEFAULT_LABEL = next(
    label for label, value in config.START_FROM_LABELS.items() if value == config.START_FROM_RAW
)
_TENSOR_ORDER_DEFAULT_LABEL = next(
    label
    for label, value in config.TENSOR_ORDER_LABELS.items()
    if value == config.TENSOR_ORDER_MRTRIX
)
# Beneath the tensor-order switch: a preview of the chosen order, volume by volume.
_TENSOR_ORDER_PREVIEWS = {
    config.TENSOR_ORDER_MRTRIX: (
        f"Volumes 0-5: {', '.join(config.TENSOR_COMPONENTS[config.TENSOR_ORDER_MRTRIX])}"
        " (MRtrix3 dwi2tensor). Read as it is."
    ),
    config.TENSOR_ORDER_FSL: (
        f"Volumes 0-5: {', '.join(config.TENSOR_COMPONENTS[config.TENSOR_ORDER_FSL])}"
        " (FSL dtifit). Rewritten into MRtrix3 order when imported; the source is only read."
    ),
}

# Fitted-input row status -> (marker, colour). The wording and the status come
# from ``form_model.fitted_row_views``; a row that blocks Run takes the strip's
# to-do amber, since each one is also a to-do row there.
_FITTED_ROW_STYLES = {
    FOUND: ("&#10003;", _STRIP_READY_COLOR),
    MISSING: ("&#9675;", _STRIP_TODO_COLOR),
    AMBIGUOUS: ("&#9675;", _STRIP_TODO_COLOR),
    CHECK_PROBLEM: ("&#9675;", _STRIP_TODO_COLOR),
    CHECK_NOTE: ("", _STRIP_RUNNING_COLOR),
    NOT_READ: ("", "gray"),
}

# A fitted folder with an issue: its whole row in the folder list is tinted
# amber, matching the readiness strip's to-do tone (never red). Whether it has
# one, and the summary, come from ``form_model.fitted_folder_views``.
_FOLDER_ISSUE_BG = "#ffe9c7"

# Where a fitted-input row says its status. An empty row the run reads says why
# in its own file field, as the placeholder; a row that needs a decision opens
# a line beneath itself; every other row uses the status column.
_FITTED_STATUS_IN_FIELD = (MISSING, CHECK_NOTE)
_FITTED_STATUS_BENEATH = (AMBIGUOUS, CHECK_PROBLEM)

# The fitted-input table's columns. A rule (``_FITTED_COL_RULE``) runs the full
# height between the two halves of a row: left of it is how the fitted-maps
# folder is searched, right of it is the file the run reads.
(
    _FITTED_COL_LABEL,
    _FITTED_COL_PATTERN,
    _FITTED_COL_COUNTER,
    _FITTED_COL_RULE,
    _FITTED_COL_FILE,
    _FITTED_COL_BROWSE,
    _FITTED_COL_CLEAR,
    _FITTED_COL_STATUS,
) = range(8)
_FITTED_PATTERN_WIDTH = 210
# A name pattern's N/M match counter: amber like a to-do while some folder
# misses the pattern, muted once every folder matches.
_COUNTER_INCOMPLETE_COLOR = _STRIP_TODO_COLOR
_COUNTER_COMPLETE_COLOR = _STRIP_RUNNING_COLOR
_FITTED_STATUS_WIDTH = 150
# One height for every row, whatever its status says.
_FITTED_ROW_HEIGHT = 26

# The two sections of the fitted-input table: (title, hint, the roles in it).
_FITTED_MAP_ROLES = map_roles(METHOD_BOTH)
_FITTED_SECTIONS = (
    (
        "Maps",
        "The tensor is read in the component order chosen above.",
        _FITTED_MAP_ROLES,
    ),
    (
        "Registration",
        "Registration runs from the preprocessed diffusion data, bvecs and bvals, unless the warp "
        "is reused.",
        tuple(role for role in ROLES if role not in _FITTED_MAP_ROLES),
    ),
)

# Console-tree status tag -> foreground colour, mirroring the Tk viewer's
# ``tag_configure`` map (Decision 8).
_ROW_TAG_COLORS = {
    "processing": config.COLORS["processing"],
    "completed": config.COLORS["success"],
    "failed": config.COLORS["error"],
}

# Quality-report warning highlight (PRD 0022 follow-up). An ROI metric outside its
# quality threshold gets a soft-red cell with bold dark-red text; a subject with
# any warning gets an amber id cell, so rows needing manual inspection stand out
# at a glance. The thresholds/direction live in the engine (report_model); the
# adapter owns only the colour.
_QR_WARN_CELL_BG = "#ffd6d6"
_QR_WARN_CELL_FG = "#8a1f1f"
_QR_WARN_SUBJECT_BG = "#ffe9c7"


def _qt_name_filter(filetypes: list | None) -> str:
    """Translate Tk ``filetypes`` tuples to a Qt name-filter string.

    ``[("NIfTI files", "*.nii *.nii.gz"), ("All files", "*.*")]`` becomes
    ``"NIfTI files (*.nii *.nii.gz);;All files (*.*)"``.
    """
    if not filetypes:
        return "All files (*.*)"
    return ";;".join(f"{label} ({patterns})" for label, patterns in filetypes)


def _sym(symbol: str, subscript: str) -> str:
    """An italic symbol with a subscript, in Qt rich text."""
    return f"<i>{symbol}</i><sub>{subscript}</sub>"


def _alps_equation(name: str, numerator: str, denominator: str) -> str:
    """``name = numerator / denominator`` as a stacked fraction, in Qt rich text."""
    return (
        "<table cellspacing='0' cellpadding='2' style='margin-top: 4px'><tr>"
        f"<td rowspan='2' valign='middle'>{name}&nbsp;=&nbsp;</td>"
        "<td align='center' style='border-bottom: 1px solid gray'>"
        f"&nbsp;{numerator}&nbsp;</td></tr>"
        f"<tr><td align='center'>&nbsp;{denominator}&nbsp;</td></tr></table>"
    )


# The index each ALPS method computes, as its paper prints it: ALPS-LAB is Taoka's
# original DTI-ALPS index; ALPS-PAS is Ajouz et al., Magn Reson Med 2026;95:1110 (eq. 4).
_ALPS_LAB_EQUATION = _alps_equation(
    "ALPS-LAB",
    f"mean({_sym('D', 'xx,proj')}, {_sym('D', 'xx,assoc')})",
    f"mean({_sym('D', 'yy,proj')}, {_sym('D', 'zz,assoc')})",
)
_ALPS_PAS_EQUATION = _alps_equation(
    "ALPS-PAS",
    f"mean({_sym('λ', 'x,proj')}, {_sym('λ', 'x,assoc')})",
    f"mean({_sym('λ', 'y,proj')}, {_sym('λ', 'z,assoc')})",
)
# Opens on an empty line; it takes two <br>, since Qt drops the first one after a table.
_ALPS_PAS_TERMS = (
    f"<br><br>{_sym('λ', 'x')} is whichever of {_sym('λ', '2')}, {_sym('λ', '3')} has its eigenvector "
    f"closer to the x axis; {_sym('λ', 'y')} (projection) or {_sym('λ', 'z')} (association) "
    "is the other."
)

# Shown under the ROI tab's method choices for the one selected: a line of prose, then
# for the ALPS method its equation, set off by a blank line on each side.
# Keys are the engine's closed vocabularies (ALPS_METHODS, ROI_METHOD_OPTIONS).
_ALPS_METHOD_HINTS = {
    "ALPS-LAB": (
        f"Uses the tensor diagonal (Dxx, Dyy, Dzz) in scanner axes.<br>{_ALPS_LAB_EQUATION}"
    ),
    "ALPS-PAS": (
        "Uses the eigenvalues, sorted by their eigenvector directions.<br>"
        f"{_ALPS_PAS_EQUATION}{_ALPS_PAS_TERMS}"
    ),
    "Both": (
        "Calculates and reports ALPS-LAB and ALPS-PAS side by side.<br>"
        f"{_ALPS_LAB_EQUATION}{_ALPS_PAS_EQUATION}{_ALPS_PAS_TERMS}"
    ),
}
_ROI_METHOD_HINTS = {
    "Standard": "Places each ROI at its template position.",
    "Adaptive": "Searches around the template positions for the best-scoring ROI pair.",
    "Both": "Runs Standard, then Adaptive, and reports both.",
}


class _HintedTree(QTreeWidget):
    """
    A list that says what to do while it is empty.

    Draws ``empty_text`` centred in the viewport, in the placeholder colour, until
    the first row arrives -- the empty state points at the next action instead of
    showing bare column headers (PRD 0032).
    """

    def __init__(self, empty_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._empty_text = empty_text

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 - Qt override
        super().paintEvent(event)
        if self.topLevelItemCount():
            return
        painter = QPainter(self.viewport())
        painter.setPen(self.palette().color(QPalette.PlaceholderText))
        rect = self.viewport().rect().adjusted(24, 0, -24, 0)
        painter.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap, self._empty_text)


class _SegmentedChoice(QWidget):
    """
    A row of exclusive toggle buttons: every option visible, the chosen one held down.

    Used where a choice decides what the run produces (ALPS method, ROI method), so
    the current answer reads at a glance instead of hiding in a closed combo box.
    Speaks the slice of the ``QComboBox`` API the adapter reads — ``currentText``,
    ``setCurrentText`` and ``currentTextChanged`` — so ``_combo`` reads it unchanged.
    """

    currentTextChanged = Signal(str)

    def __init__(self, options: list[str], parent: QWidget | None = None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QPushButton] = {}
        for option in options:
            button = QPushButton(option)
            button.setCheckable(True)
            button.setMinimumWidth(84)
            self._group.addButton(button)
            self._buttons[option] = button
            row.addWidget(button)
        row.addStretch()
        # The held-down option takes the platform's selection colour, so the current
        # answer is unmistakable without bringing a new colour into the app.
        self.setStyleSheet(
            "QPushButton:checked {"
            " background-color: palette(highlight); color: palette(highlighted-text); }"
        )
        self._group.buttonToggled.connect(
            lambda button, checked: checked and self.currentTextChanged.emit(button.text())
        )

    def currentText(self) -> str:  # noqa: N802 - mirrors QComboBox
        checked = self._group.checkedButton()
        return checked.text() if checked is not None else ""

    def setCurrentText(self, text: str) -> None:  # noqa: N802 - mirrors QComboBox
        self._buttons[text].setChecked(True)

    def setOptionToolTip(self, option: str, tip: str) -> None:  # noqa: N802 - Qt naming
        self._buttons[option].setToolTip(tip)


@dataclass(frozen=True)
class _FittedRowWidgets:
    """
    The widgets of one fitted-input row on Data Input.

    ``status`` is the status column's cell and ``detail`` the line beneath the
    row, hidden unless the row needs a decision. ``counter`` is the name
    pattern's N/M match counter, shown only when ``form_model`` gives one.
    """

    label: QLabel
    pattern: QLineEdit
    counter: QLabel
    edit: QLineEdit
    browse: QPushButton
    clear: QPushButton
    status: QLabel
    detail: QLabel

    @property
    def row(self) -> tuple[QWidget, ...]:
        """The row's own line: shown or hidden, and greyed out, together."""
        return (self.label, self.pattern, self.edit, self.browse, self.clear, self.status)

    @property
    def inputs(self) -> tuple[QWidget, ...]:
        """What is greyed out while the run does not read the row."""
        return (self.label, self.pattern, self.edit, self.browse, self.clear)


def _typed_path(text: str) -> str:
    """A path as the user typed it, made absolute with ``~`` expanded."""
    return os.path.abspath(os.path.expanduser(text))


class DTIALPSApplication(QMainWindow):
    """
    Main application window for DTI-ALPS processing (Qt adapter).

    Features:
    - Pipeline stage navigation (checkable button column + QStackedWidget)
    - Progress tracking and logging
    - Background processing
    """

    # Initial (width, alignment) for each batch-results column, keyed by the
    # stable column key from build_batch_results_table. Mirrors the Tk adapter's
    # _BATCH_COLUMN_LAYOUT (Decision 8): a key-based map collapsing the former
    # per-method subject/status widths to a single value.
    _BATCH_COLUMN_LAYOUT = {
        "subject": (120, Qt.AlignLeft),
        "lab_left": (80, Qt.AlignCenter),
        "lab_right": (80, Qt.AlignCenter),
        "lab_combined": (90, Qt.AlignCenter),
        "pas_left": (80, Qt.AlignCenter),
        "pas_right": (80, Qt.AlignCenter),
        "pas_combined": (90, Qt.AlignCenter),
        "alps_left": (100, Qt.AlignCenter),
        "alps_right": (100, Qt.AlignCenter),
        "alps_combined": (100, Qt.AlignCenter),
        "status": (80, Qt.AlignCenter),
    }
    _BATCH_COLUMN_DEFAULT = (100, Qt.AlignCenter)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle(config.APP_NAME)
        self.resize(config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
        self.setMinimumSize(config.WINDOW_MIN_WIDTH, config.WINDOW_MIN_HEIGHT)

        # State
        self.current_page = "data"
        self.worker = None
        self.result_queue = None
        self.result_model = None  # Presentation model translating worker messages to intents
        self.cancel_event: threading.Event | None = None
        # The run log is the engine's LogFileSink (processing/run_log.py), composed
        # around the worker callback -- not a file this adapter owns.
        self.log_sink: LogFileSink | None = None

        # Batch processing state
        self.subject_files_list: list[SubjectFiles] = []
        self.batch_state: BatchState | None = None

        # preflight arguments -> the engine commands missing on PATH; see _missing_tools.
        self._preflight_cache: dict[tuple[bool, str, bool], tuple[str, ...]] = {}

        # Quality Report page state (PRD 0022). Its own model, worker, queue, and
        # cancel event — a channel wholly separate from the pipeline's, so a
        # report run never touches batch state. ``qr_view`` is the last generated
        # view (kept for Save-As); ``qr_subject_checks`` maps subject id ->
        # checkbox for the shape-driven subject list.
        self.report_model = QualityReportModel()
        self.qr_view: QualityReportView | None = None
        self.qr_worker: ReportWorker | None = None
        self.qr_result_queue: queue.Queue | None = None
        self.qr_cancel_event: threading.Event | None = None
        self.qr_subject_checks: dict[str, QCheckBox] = {}

        # Per-page widgets (all pages resident in the stack) and their nav
        # entries; the synB0 toggle only hides/shows entries, never the pages.
        self.pages: dict[str, QWidget] = {}
        self.nav_buttons: dict[str, QPushButton] = {}
        self.page_titles: dict[str, str] = {}
        self.advanced_page_ids = frozenset(page_id for page_id, _ in config.ADVANCED_PAGES)

        # CLI option-row handles, keyed stage -> option name (Decision 9); the Qt
        # twin of the Tk adapter's ``cli_option_vars``. Populated in region (c-i).
        self.cli_option_rows: dict[str, dict] = {}
        # The ROI shapes list (PRD 0025): the adapter holds the ordered entries
        # and the list widget is redrawn from them, never read back.
        self.roi_shapes: list[RoiShape] = list(DEFAULT_ROI_SHAPES)
        # The fitted-input rows (PRD 0030): which file each role holds and
        # whether it was picked by hand. Like the ROI shapes, the adapter holds
        # them and the row widgets are redrawn from them.
        self.fitted_rows: tuple[FittedRow, ...] = EMPTY_FITTED_ROWS
        self.fitted_row_widgets: dict[str, _FittedRowWidgets] = {}
        # The list of fitted-maps folders (PRD 0031), each with the engine's
        # last check of it. Kept for the session beside the raw subject list,
        # and like it never saved.
        self.fitted_folders: tuple[FittedFolder, ...] = ()
        # The list position of the folder the role table shows (PRD 0031
        # decision 9); ``form_model.shown_fitted_folder`` keeps it in range.
        self.selected_fitted_folder = 0
        # Each role's name pattern (PRD 0030 decision 10): remembered between
        # launches, so loaded here and saved on every change.
        self._settings = open_settings()
        self.fitted_patterns: dict[str, str] = load_fitted_patterns(self._settings)
        # Output-retention checkboxes, populated in region (c-ii).
        self.output_option_checks: dict[str, QWidget] = {}

        # Build UI
        self._create_toolbar()
        self._create_readiness_strip()
        self._create_main_layout()

        # Open on Data Input (PRD 0027, Decision 8).
        self._show_page("data")
        self._update_run_button_state()

    # ------------------------------------------------------------------ #
    # Form snapshot
    # ------------------------------------------------------------------ #
    def _txt(self, name: str, default: str = "") -> str:
        w = getattr(self, name, None)
        return w.text() if w is not None else default

    def _readout_raw(self) -> str:
        """The readout field as the form takes it: text, locale-free, no unit."""
        spin = getattr(self, "readout_spin", None)
        return str(spin.value()) if spin is not None else str(config.DEFAULT_READOUT_TIME)

    def _checked(self, name: str, default: bool) -> bool:
        w = getattr(self, name, None)
        return w.isChecked() if w is not None else default

    def _combo(self, name: str, default: str) -> str:
        w = getattr(self, name, None)
        return w.currentText() if w is not None else default

    def _start_from(self) -> str:
        """The selector's start point, as the protocol's ``start_from`` value."""
        return config.START_FROM_LABELS[self._combo("start_from_choice", _START_FROM_DEFAULT_LABEL)]

    def _tensor_order(self) -> str:
        """The tensor-order switch, as the protocol's ``tensor_order`` value."""
        label = self._combo("tensor_order_choice", _TENSOR_ORDER_DEFAULT_LABEL)
        return config.TENSOR_ORDER_LABELS[label]

    def _form_state(self) -> FormState:
        """
        Snapshot the Qt form widgets into a tk-free ``FormState``.

        Every widget is read through a "not built yet" fallback so this stays
        safe when called during construction (before later-region widgets
        exist) — the Qt analogue of the Tk adapter's lifecycle-safe reads. The
        model always receives a fully-populated snapshot.

        Unlike the Tk snapshot there is no ``TclError`` guard for FA: FA is a
        bounded ``QDoubleSpinBox`` (Decision 10), so ``.value()`` is always a
        valid float. Readout stays free-text and its raw string flows through
        unchanged, so ``compute_readiness`` still blocks Run on an invalid
        readout.
        """
        fa_spin = getattr(self, "fa_threshold_spin", None)
        fa_threshold = fa_spin.value() if fa_spin is not None else config.FA_THRESHOLD

        output_flags = {key: chk.isChecked() for key, chk in self.output_option_checks.items()}
        search = {name: spin.value() for name, spin in self.adaptive_search_spins.items()}
        cli_options = {
            stage: {
                name: OptionState(
                    enabled=handle["is_enabled"](),
                    value=handle["value"](),
                    type=handle["type"],
                )
                for name, handle in stage_rows.items()
            }
            for stage, stage_rows in self.cli_option_rows.items()
        }

        return FormState(
            run_denoising=self._checked("run_denoising_check", True),
            run_degibbs=self._checked("run_degibbs_check", True),
            pe_direction=self._combo("pe_combo", config.DEFAULT_PE_DIRECTION),
            auto_pe_direction=self._checked("pe_auto_check", True),
            readout_auto=self._checked("readout_auto_check", True),
            readout_raw=self._readout_raw(),
            rpe_scheme=self._combo("rpe_combo", config.DEFAULT_RPE_SCHEME),
            use_synb0=self._checked("synb0_check", False),
            synb0_output_dir_raw=self._txt("synb0_output_dir_edit", ""),
            fa_threshold=fa_threshold,
            alps_method=self._combo("alps_method_choice", config.DEFAULT_ALPS_METHOD),
            adaptive_roi_placement=self._combo("roi_method_choice", config.DEFAULT_ROI_METHOD),
            search_x=search["search_x"],
            search_y=search["search_y"],
            search_z=search["search_z"],
            max_pair_y_offset=search["max_pair_y_offset"],
            max_pair_z_offset=search["max_pair_z_offset"],
            output_dir=self._txt("output_dir_edit", ""),
            staging_enabled=self._checked("staging_enabled_check", False),
            staging_dir_raw=self._txt("staging_dir_edit", ""),
            start_from=self._start_from(),
            fitted_folders=self.fitted_folders,
            fitted_rows=self.fitted_rows,
            selected_fitted_folder=self.selected_fitted_folder,
            reuse_warp=self._checked("reuse_warp_check", False),
            tensor_order=self._tensor_order(),
            fitted_patterns=self.fitted_patterns,
            id_depth=self.id_depth_spin.value(),
            roi_shapes=tuple(self.roi_shapes),
            output_flags=output_flags,
            cli_options=cli_options,
        )

    def _run_subjects(self, form_state: FormState) -> list[SubjectFiles]:
        """The run's subjects: the discovered list, or the fitted start point's own."""
        if is_fitted(form_state):
            return fitted_subjects(form_state)
        return self.subject_files_list

    def _fitted_start(self, form_state: FormState) -> FittedStart | None:
        """
        Ask the engine about the fitted inputs; None off the fitted start point.

        With at most one folder the rows are the run's input, and they are
        inspected here, not cached: the files can change under the app (the
        user fixes what a row reports), and inspection reads only headers. Any
        form change, or the Re-check button, asks again. With two or more, each
        folder carries its own check (``_check_fitted_folders``).
        """
        if not is_fitted(form_state):
            return None
        subjects = fitted_subjects(form_state)
        asked = [(s.fitted_inputs, s.subject_id) for s in subjects] or [
            (fitted_inputs(form_state), "")
        ]
        output_refused = any(
            output_enters_fitted_inputs(form_state.output_dir, inputs, subject_id) is not None
            for inputs, subject_id in asked
        )
        if has_several_folders(form_state):
            return FittedStart(output_refused=output_refused)
        return FittedStart(
            inspection=inspect_fitted_inputs(fitted_inputs(form_state), form_state.alps_method),
            output_refused=output_refused,
        )

    def _check_fitted_folders(self, paths: Sequence[str]) -> tuple[FittedFolder, ...]:
        """
        Ask the engine about each fitted-maps folder in ``paths``.

        Every role is looked for, whatever the ALPS method, so a row hidden now
        is already filled when a change of method shows it; the headers read
        are those of the roles the run reads. Synchronous, behind a busy cursor
        (PRD 0031 decision 14).
        """
        if not paths:
            return ()
        form_state = self._form_state()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            checked = []
            for path in paths:
                discovery = discover_fitted_inputs(path, METHOD_BOTH, self.fitted_patterns)
                inputs = fitted_folder_inputs(form_state, discovery)
                inspection = inspect_fitted_inputs(inputs, form_state.alps_method)
                checked.append(FittedFolder(path, discovery, inspection))
            return tuple(checked)
        finally:
            QApplication.restoreOverrideCursor()

    def _recheck_fitted_folders(self, roles: Collection[str] | None = None) -> None:
        """
        Check every listed folder again, and redraw.

        ``roles`` is ``form_model.rows_for_folders``'s: the rows that take what
        the first folder now holds. All of them for the Re-check button, the
        edited ones for a name pattern, none when only the roles read changed.
        """
        self.fitted_folders = self._check_fitted_folders([f.path for f in self.fitted_folders])
        self.fitted_rows = rows_for_folders(self.fitted_rows, self.fitted_folders, roles)
        self._update_run_button_state()

    def _missing_tools(self, query: tuple[bool, str, bool]) -> tuple[str, ...]:
        """
        The engine commands not on PATH for this run, probed once per question.

        ``query`` is ``form_model.preflight_query``: the route, the start point
        and whether a warp is reused. Cached because this runs on every
        keystroke that touches the form, and a probe is ~15 ``shutil.which``
        calls. PATH is fixed for the life of the process, so a stale answer is
        not reachable -- but each question needs its own answer (the synB0 route
        drops ``dwifslpreproc`` and adds ``eddy``; an ROI-only run needs only the
        registration tools), hence a dict rather than one value.
        """
        if query not in self._preflight_cache:
            from ..processing.commands import preflight

            self._preflight_cache[query] = tuple(preflight(*query))
        return self._preflight_cache[query]

    def _update_run_button_state(self):
        """Enable/disable the Run button and refresh the readiness strip."""
        form_state = self._form_state()
        subjects = self._run_subjects(form_state)
        fitted = self._fitted_start(form_state)
        # Preflight gates Run the same way it gates ``dti-alps run`` (exit 3):
        # without it a missing fnirt only surfaces as a stage-7 failure, hours
        # into a batch.
        missing_tools = self._missing_tools(preflight_query(form_state))
        readiness = compute_readiness(form_state, subjects, missing_tools, fitted)
        blockers = compute_blockers(form_state, subjects, missing_tools, fitted)
        # While a run is in flight, Run stays disabled regardless of readiness.
        running = self.worker is not None and self.worker.is_alive()
        self.run_btn.setEnabled(readiness.can_run and not running)
        self._update_readiness_strip(readiness, running, blockers)
        self._refresh_fitted_panel(form_state, subjects, fitted)
        # Every change to either list ends here, so the list buttons follow it.
        self._update_subject_list_buttons()
        self._update_fitted_list_buttons()
        self._update_subject_id_hint()
        # The copyable command mirrors the same paths, so it refreshes on the
        # same signal the Run button does rather than needing its own wiring.
        self._refresh_equivalent_command()

    # ------------------------------------------------------------------ #
    # Toolbar
    # ------------------------------------------------------------------ #
    def _create_toolbar(self):
        """Create the centered two-button toolbar (Run + Cancel)."""
        self.toolbar_widget = QWidget()
        layout = QHBoxLayout(self.toolbar_widget)
        layout.addStretch()

        self.run_btn = QPushButton("Run Pipeline")
        self.run_btn.setStyleSheet(_RUN_BUTTON_QSS)
        self.run_btn.clicked.connect(self._run_pipeline)
        self.run_btn.setEnabled(False)
        layout.addWidget(self.run_btn)

        # Cancel is created here but stays inert until the run path lands (region
        # d). Disabled except during a run (Decision 7).
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._cancel_pipeline)
        self.cancel_btn.setEnabled(False)
        layout.addWidget(self.cancel_btn)

        layout.addStretch()

    def _create_readiness_strip(self):
        """
        Create the always-visible readiness strip under the toolbar.

        A container whose rows are rebuilt each time by
        :meth:`_update_readiness_strip` — outstanding-requirement to-do rows
        (from ``form_model.compute_blockers``), a green ready line, or a muted
        running line. Lives outside the content stack so it survives navigation
        while the user jumps between pages to clear each blocker.
        """
        self.readiness_strip = QWidget()
        strip_layout = QVBoxLayout(self.readiness_strip)
        strip_layout.setContentsMargins(0, 2, 0, 4)
        strip_layout.setSpacing(1)
        self.readiness_strip_layout = strip_layout

    def _navigate_to(self, target: str):
        """Route a blocker row's semantic target to the matching nav page."""
        if target in (NAV_DATA_INPUT, NAV_SYNB0, NAV_ROI):
            self._show_page(target)

    def _clear_readiness_strip(self):
        """Remove all rows from the strip layout."""
        while self.readiness_strip_layout.count():
            item = self.readiness_strip_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # deleteLater waits for the event loop: hide now, or the old row
                # is still drawn under the new ones until then.
                widget.hide()
                widget.deleteLater()

    def _strip_label(self, markup: str, color: str) -> QLabel:
        """A centered strip row rendered from rich text in ``color``."""
        label = QLabel(markup)
        label.setTextFormat(Qt.RichText)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet(f"color: {color};")
        return label

    def _update_readiness_strip(
        self, readiness: Readiness | None, running: bool, blockers: Sequence[Blocker] = ()
    ):
        """Rebuild the strip for the current run/ready/blocked state."""
        self._clear_readiness_strip()

        if running:
            self.readiness_strip_layout.addWidget(
                self._strip_label("&#9654; Running &mdash; see Console", _STRIP_RUNNING_COLOR)
            )
            return

        if not blockers:
            self.readiness_strip_layout.addWidget(
                self._strip_label(f"&#10003; {readiness.ready_text}", _STRIP_READY_COLOR)
            )
            return

        for blocker in blockers:
            # NAV_NONE rows (a missing external tool) are plain text: there is no
            # page that fixes them, and a dead link reads as a broken one.
            if blocker.target == NAV_NONE:
                self.readiness_strip_layout.addWidget(
                    self._strip_label(f"&#9675; {blocker.text}", _STRIP_TODO_COLOR)
                )
                continue
            row = self._strip_label(
                f'&#9675; <a href="{blocker.target}" '
                f'style="color: {_STRIP_TODO_COLOR};">{blocker.text}</a>',
                _STRIP_TODO_COLOR,
            )
            row.linkActivated.connect(self._navigate_to)
            self.readiness_strip_layout.addWidget(row)

    def _create_main_layout(self):
        """Create the sidebar (nav) + content stack."""
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.addWidget(self.toolbar_widget)
        outer.addWidget(self.readiness_strip)

        body = QHBoxLayout()
        outer.addLayout(body)

        # Left sidebar: nav column
        self.sidebar = QWidget()
        self.sidebar.setFixedWidth(200)
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.sidebar)

        # Exclusive group so exactly one nav button is :checked at a time
        # (native selection marks the current page — Decision 6).
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)

        # Sidebar (PRD 0027): Console, then Setup / Results / Advanced processing.
        # Pages are never numbered; the synB0 toggle only shows/hides the
        # mode-dependent entries (_apply_mode_pages).
        self._add_nav_entry(sidebar_layout, "console", "Console", title="Main Console")

        sidebar_layout.addWidget(_hline())
        sidebar_layout.addWidget(_bold(QLabel("Setup")))
        for page_id, label in config.SETUP_PAGES:
            self._add_nav_entry(sidebar_layout, page_id, label)

        sidebar_layout.addWidget(_hline())
        sidebar_layout.addWidget(_bold(QLabel("Results")))
        for page_id, label in config.RESULTS_PAGES:
            self._add_nav_entry(sidebar_layout, page_id, label)

        sidebar_layout.addWidget(_hline())
        # Advanced processing: collapsed on every launch and never persisted; once
        # expanded it stays open for the session (Decision 6).
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText("Advanced processing")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setAutoRaise(True)
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.RightArrow)
        font = self.advanced_toggle.font()
        font.setBold(True)
        self.advanced_toggle.setFont(font)
        self.advanced_toggle.toggled.connect(self._set_advanced_expanded)
        sidebar_layout.addWidget(self.advanced_toggle)

        self.advanced_container = QWidget()
        advanced_layout = QVBoxLayout(self.advanced_container)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        for page_id, label in config.ADVANCED_PAGES:
            self._add_nav_entry(advanced_layout, page_id, label)
        self.advanced_container.setVisible(False)
        sidebar_layout.addWidget(self.advanced_container)

        sidebar_layout.addStretch()

        # Right content area: a plain page heading over the resident page stack.
        # No box around the page -- the sidebar already says where you are, and a
        # border here nests every page's own groups one level deeper (PRD 0032).
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        self.page_heading = QLabel()
        heading_font = self.page_heading.font()
        heading_font.setBold(True)
        heading_font.setPointSizeF(heading_font.pointSizeF() + 4)
        self.page_heading.setFont(heading_font)
        content_layout.addWidget(self.page_heading)
        self.content_stack = QStackedWidget()
        content_layout.addWidget(self.content_stack, stretch=1)
        body.addWidget(content, stretch=1)

        # Build all pages (resident). Console first (drain target); the rest are
        # filled in by later regions.
        self._create_console_page()
        self._create_data_page()
        self._create_dwidenoise_page()
        self._create_mrdegibbs_page()
        self._create_dwifslpreproc_page()
        self._create_synb0_page()
        self._create_eddy_page()
        self._create_dwi2tensor_page()
        self._create_tensor2metric_page()
        self._create_registration_page()
        self._create_roi_page()
        self._create_output_setup_page()
        self._create_results_page()
        self._create_results_viewing_page()
        self._create_quality_report_page()

        # The synB0 checkbox now exists: hide the other mode's entries.
        self._apply_mode_pages()

    def _add_nav_entry(
        self, layout: QVBoxLayout, page_id: str, label: str, title: str | None = None
    ) -> None:
        """Add a checkable nav button for ``page_id``; ``title`` defaults to ``label``."""
        btn = QPushButton(label)
        btn.setCheckable(True)
        btn.clicked.connect(lambda _checked=False, pid=page_id: self._show_page(pid))
        self.nav_group.addButton(btn)
        layout.addWidget(btn)
        self.nav_buttons[page_id] = btn
        self.page_titles[page_id] = title or label

    def _register_page(self, page_id: str, widget: QWidget) -> QWidget:
        """Add ``widget`` to the resident stack under ``page_id`` and return it."""
        self.pages[page_id] = widget
        self.content_stack.addWidget(widget)
        return widget

    # ------------------------------------------------------------------ #
    # Navigation
    # ------------------------------------------------------------------ #
    def _show_page(self, page_id: str):
        """Show ``page_id``, title the content area, and mark its nav button."""
        self.current_page = page_id
        self.content_stack.setCurrentWidget(self.pages[page_id])
        self.page_heading.setText(self.page_titles[page_id])
        if page_id in self.advanced_page_ids:
            self.advanced_toggle.setChecked(True)
        self.nav_buttons[page_id].setChecked(True)

    def _set_advanced_expanded(self, expanded: bool):
        """Show or hide the Advanced processing entries."""
        self.advanced_container.setVisible(expanded)
        self.advanced_toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)

    def _apply_mode_pages(self):
        """
        Show only the entries that affect this run (``form_model.hidden_pages``).

        Only the nav entries hide; the pages stay resident with their widget
        values, so switching mode or start point back restores them.
        """
        hidden = hidden_pages(self._form_state())
        for page_id, btn in self.nav_buttons.items():
            btn.setVisible(page_id not in hidden)
        if self.current_page in hidden:
            self._show_page("data")

    # ------------------------------------------------------------------ #
    # Console page (drain target)
    # ------------------------------------------------------------------ #
    def _create_console_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        status_group = QGroupBox("Processing Status")
        status_layout = QVBoxLayout(status_group)
        self.console_tree = QTreeWidget()
        self.console_tree.setColumnCount(2)
        self.console_tree.setHeaderLabels(["Subject ID", "Status"])
        self.console_tree.setRootIsDecorated(False)
        self.console_tree.setColumnWidth(0, 200)
        status_layout.addWidget(self.console_tree)
        layout.addWidget(status_group, stretch=1)

        output_group = QGroupBox("Console Output")
        output_layout = QVBoxLayout(output_group)
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        output_layout.addWidget(self.log_text)
        layout.addWidget(output_group, stretch=1)

        self._register_page("console", page)

    def _create_data_page(self):
        """Create the batch data-input page (subjects + common params + output)."""
        page = QWidget()
        layout = QVBoxLayout(page)

        # --- Start point (PRD 0028) --------------------------------------- #
        start_row = QHBoxLayout()
        start_row.addWidget(QLabel("Run:"))
        self.start_from_choice = _SegmentedChoice(list(config.START_FROM_LABELS))
        for label, start_from in config.START_FROM_LABELS.items():
            self.start_from_choice.setOptionToolTip(label, config.START_FROM_TOOLTIPS[start_from])
        self.start_from_choice.setCurrentText(_START_FROM_DEFAULT_LABEL)
        self.start_from_choice.currentTextChanged.connect(self._on_start_from_change)
        start_row.addWidget(self.start_from_choice, stretch=1)
        layout.addLayout(start_row)

        # Shown only on the raw start point; hidden widgets keep their values.
        self._raw_only_widgets: list[QWidget] = []

        # --- Subject folders ---------------------------------------------- #
        folders_group = QGroupBox("Subject Folders")
        folders_layout = QVBoxLayout(folders_group)

        self.subjects_tree = _HintedTree(
            "No subjects yet. Use Add Folder\u2026 to add a folder of diffusion data: each run "
            "needs a .nii.gz image with matching .bvec and .bval files."
        )
        self.subjects_tree.setColumnCount(4)
        self.subjects_tree.setHeaderLabels(
            ["Subject ID", "Folder Path", "Files Found", "Reverse PE Image"]
        )
        self.subjects_tree.setRootIsDecorated(False)
        self.subjects_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.subjects_tree.setColumnWidth(0, 150)
        self.subjects_tree.setColumnWidth(1, 400)
        self.subjects_tree.setColumnWidth(2, 220)
        folders_layout.addWidget(self.subjects_tree, stretch=1)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add Folder...")
        add_btn.clicked.connect(self._add_subject_folder)
        btn_row.addWidget(add_btn)
        self.remove_subjects_btn = QPushButton("Remove Selected")
        self.remove_subjects_btn.clicked.connect(self._remove_selected_subjects)
        btn_row.addWidget(self.remove_subjects_btn)
        # Discovery only guesses the reverse-PE image from file names; this is
        # the GUI twin of the CLI's --rpe, for when the guess is wrong or absent.
        self.set_rpe_btn = QPushButton("Set Reverse PE Image...")
        self.set_rpe_btn.setToolTip(
            "Choose the reverse phase-encoding b=0 image for the selected subject(s).\n"
            "It is used when the RPE scheme is 'pair'; the Reverse PE Image column\n"
            "shows what each subject currently has."
        )
        self.set_rpe_btn.clicked.connect(self._set_reverse_pe_for_selected)
        btn_row.addWidget(self.set_rpe_btn)
        # Set apart: it empties the whole list, not the selection.
        btn_row.addSpacing(24)
        self.clear_subjects_btn = QPushButton("Clear All")
        self.clear_subjects_btn.clicked.connect(self._clear_all_subjects)
        btn_row.addWidget(self.clear_subjects_btn)
        btn_row.addStretch()

        self.remove_subjects_action = QAction("Remove", self.subjects_tree)
        self.remove_subjects_action.triggered.connect(self._remove_selected_subjects)
        self.set_rpe_action = QAction("Set Reverse PE Image...", self.subjects_tree)
        self.set_rpe_action.triggered.connect(self._set_reverse_pe_for_selected)
        self.subjects_tree.addActions([self.remove_subjects_action, self.set_rpe_action])
        self.subjects_tree.setContextMenuPolicy(Qt.ActionsContextMenu)
        self.subjects_tree.itemSelectionChanged.connect(self._update_subject_list_buttons)

        # The GUI twin of the CLI's --id-depth. It sits with the subject list
        # because what it changes is the Subject ID column, which is a preview
        # of the output folder names the run will produce.
        # What the depth does, said in place: the raw twin of the fitted panel's
        # "Subject ID: ..." line (PRD 0032).
        self.subject_id_hint = QLabel()
        btn_row.addWidget(self.subject_id_hint)
        btn_row.addSpacing(12)
        btn_row.addWidget(QLabel("ID depth:"))
        self.id_depth_spin = QSpinBox()
        self.id_depth_spin.setRange(1, 8)
        self.id_depth_spin.setValue(DEFAULT_ID_DEPTH)
        self.id_depth_spin.setToolTip(
            "How many trailing path components name each subject.\n"
            "Raise it when subjects would otherwise share an id — a BIDS tree\n"
            "names every leaf folder 'dwi', so depth 3 gives sub-01_ses-1_dwi.\n"
            "Equivalent to the CLI's --id-depth."
        )
        self.id_depth_spin.valueChanged.connect(self._on_id_depth_change)
        btn_row.addWidget(self.id_depth_spin)

        folders_layout.addLayout(btn_row)

        layout.addWidget(folders_group, stretch=1)
        self._raw_only_widgets.append(folders_group)

        self.fitted_group = self._build_fitted_group()
        self.fitted_group.setVisible(False)
        layout.addWidget(self.fitted_group, stretch=1)

        # --- Common parameters -------------------------------------------- #
        params_group = QGroupBox("Common Parameters")
        params = QGridLayout(params_group)

        # Label, value, then the option -- each value beside its own label, the
        # option greying the value out while it is on (PRD 0032).
        params.addWidget(QLabel("PE Direction:"), 0, 0)
        self.pe_combo = QComboBox()
        self.pe_combo.addItems(config.PE_DIRECTIONS)
        self.pe_combo.setCurrentText(config.DEFAULT_PE_DIRECTION)
        self.pe_combo.setEnabled(False)  # auto mode
        params.addWidget(self.pe_combo, 0, 1)
        self.pe_auto_check = QCheckBox("Auto from JSON")
        self.pe_auto_check.setChecked(True)
        self.pe_auto_check.toggled.connect(self._on_pe_auto_change)
        params.addWidget(self.pe_auto_check, 0, 2)

        params.addWidget(QLabel("Readout Time:"), 1, 0)
        # A spinbox rules out unparseable input; the form still receives text,
        # so the readiness check on it stays the backstop.
        self.readout_spin = QDoubleSpinBox()
        self.readout_spin.setDecimals(4)
        self.readout_spin.setRange(0.0001, 1.0)
        self.readout_spin.setSingleStep(0.001)
        self.readout_spin.setSuffix(" s")
        self.readout_spin.setValue(config.DEFAULT_READOUT_TIME)
        self.readout_spin.setEnabled(False)  # auto mode
        self.readout_spin.valueChanged.connect(self._update_run_button_state)
        params.addWidget(self.readout_spin, 1, 1)
        self.readout_auto_check = QCheckBox("Auto from JSON/NIfTI")
        self.readout_auto_check.setChecked(True)
        self.readout_auto_check.toggled.connect(self._on_readout_auto_change)
        params.addWidget(self.readout_auto_check, 1, 2)

        params.addWidget(QLabel("RPE Scheme:"), 2, 0)
        self.rpe_combo = QComboBox()
        self.rpe_combo.addItems(list(config.RPE_SCHEMES.keys()))
        self.rpe_combo.setCurrentText(config.DEFAULT_RPE_SCHEME)
        self.rpe_combo.currentTextChanged.connect(self._on_rpe_combo_change)
        params.addWidget(self.rpe_combo, 2, 1)
        self.rpe_desc_label = QLabel(config.RPE_SCHEMES.get(config.DEFAULT_RPE_SCHEME, ""))
        params.addWidget(self.rpe_desc_label, 2, 2)

        self.synb0_check = QCheckBox("Use synB0-DISCO outputs instead of dwifslpreproc")
        self.synb0_check.toggled.connect(self._on_synb0_toggle)
        params.addWidget(self.synb0_check, 3, 1, 1, 2)
        params.setColumnStretch(2, 1)

        layout.addWidget(params_group)
        self._raw_only_widgets.append(params_group)

        # --- Output ------------------------------------------------------- #
        out_group = QGroupBox("Output")
        out = QGridLayout(out_group)

        out.addWidget(QLabel("Output Directory:"), 0, 0, Qt.AlignLeft)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.textChanged.connect(self._update_run_button_state)
        out.addWidget(self.output_dir_edit, 0, 1)
        out_browse = QPushButton("Browse...")
        out_browse.clicked.connect(self._browse_output_dir)
        out.addWidget(out_browse, 0, 2)

        out.setColumnStretch(1, 1)

        layout.addWidget(out_group)

        # The whole page scrolls when the window is short: the fitted role grid
        # keeps its full height rather than scrolling inside the page.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(page)
        self._register_page("data", scroll)

    def _build_fitted_group(self) -> QGroupBox:
        """The fitted start point's input: a folder field, then one row per role."""
        group = QGroupBox("Fitted Inputs")
        box = QVBoxLayout(group)

        self.fitted_folders_tree = _HintedTree(
            "No folders yet. Use Add Folder\u2026 to add a subject's folder of DTI-fitting "
            "output, or a folder holding several."
        )
        self.fitted_folders_tree.setColumnCount(3)
        self.fitted_folders_tree.setHeaderLabels(["Subject ID", "Folder", "Status"])
        self.fitted_folders_tree.setRootIsDecorated(False)
        self.fitted_folders_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.fitted_folders_tree.setColumnWidth(0, 150)
        self.fitted_folders_tree.setColumnWidth(1, 500)
        # About five rows: enough to see a batch's shape, leaving the page to the
        # role grid below.
        tree = self.fitted_folders_tree
        row_height = tree.fontMetrics().height() + 6
        tree.setFixedHeight(
            tree.header().sizeHint().height() + 5 * row_height + 2 * tree.frameWidth()
        )
        self.fitted_folders_tree.currentItemChanged.connect(self._on_fitted_folder_selected)
        box.addWidget(self.fitted_folders_tree)

        row = QHBoxLayout()
        add = QPushButton("Add Folder...")
        add.setToolTip(
            "Add one subject's folder, or a folder holding several: when the FA name "
            "pattern matches nothing in the folder picked, every folder directly inside "
            "it is added as a subject."
        )
        add.clicked.connect(self._add_fitted_folder)
        row.addWidget(add)
        self.remove_fitted_btn = QPushButton("Remove Selected")
        self.remove_fitted_btn.clicked.connect(self._remove_selected_fitted_folders)
        row.addWidget(self.remove_fitted_btn)
        self.remove_fitted_action = QAction("Remove", self.fitted_folders_tree)
        self.remove_fitted_action.triggered.connect(self._remove_selected_fitted_folders)
        self.fitted_folders_tree.addAction(self.remove_fitted_action)
        self.fitted_folders_tree.setContextMenuPolicy(Qt.ActionsContextMenu)
        self.fitted_folders_tree.itemSelectionChanged.connect(self._update_fitted_list_buttons)
        recheck = QPushButton("Re-check")
        recheck.setToolTip("Look at every folder and the chosen files again.")
        recheck.clicked.connect(lambda: self._recheck_fitted_folders())
        row.addWidget(recheck)
        row.addStretch()
        box.addLayout(row)

        id_row = QHBoxLayout()
        self.fitted_subject_label = QLabel()
        id_row.addWidget(self.fitted_subject_label, stretch=1)
        # One ID-depth rule for both start points: this spinner and the subject
        # list's mirror each other, and the form reads the latter.
        id_row.addWidget(QLabel("ID depth:"))
        self.fitted_id_depth_spin = QSpinBox()
        self.fitted_id_depth_spin.setRange(
            self.id_depth_spin.minimum(), self.id_depth_spin.maximum()
        )
        self.fitted_id_depth_spin.setValue(self.id_depth_spin.value())
        self.fitted_id_depth_spin.setToolTip(self.id_depth_spin.toolTip())
        self.fitted_id_depth_spin.valueChanged.connect(self.id_depth_spin.setValue)
        self.id_depth_spin.valueChanged.connect(self.fitted_id_depth_spin.setValue)
        id_row.addWidget(self.fitted_id_depth_spin)
        box.addLayout(id_row)

        # Warp reuse: one choice for the whole run. Off on every launch and
        # never saved (PRD 0031 decision 15).
        self.reuse_warp_check = QCheckBox("Reuse each folder's registration warp")
        self.reuse_warp_check.setToolTip(
            "On: the warp (and the brain mask, when there is one) is read from the fitted "
            "inputs and registration is skipped.\n"
            "Off: registration runs from the preprocessed diffusion data, bvecs and bvals."
        )
        # Which roles the run reads changes, so every folder is checked again.
        self.reuse_warp_check.toggled.connect(lambda: self._recheck_fitted_folders(roles=()))
        box.addWidget(self.reuse_warp_check)

        # Tensor order: one choice for the whole run, the order every
        # subject's tensor was written in.
        order_row = QHBoxLayout()
        order_row.addWidget(QLabel("Tensor order:"))
        self.tensor_order_choice = _SegmentedChoice(list(config.TENSOR_ORDER_LABELS))
        self.tensor_order_choice.setToolTip(
            "The order of the tensor's six volumes.\n"
            "MRtrix3 tensor order: as dwi2tensor writes it.\n"
            "FSL tensor order: as dtifit writes it (the *_tensor file of dtifit --save_tensor)."
        )
        self.tensor_order_choice.currentTextChanged.connect(self._on_tensor_order_change)
        order_row.addWidget(self.tensor_order_choice, stretch=1)
        box.addLayout(order_row)
        self.tensor_order_preview = QLabel()
        self.tensor_order_preview.setWordWrap(True)
        self.tensor_order_preview.setStyleSheet("color: gray;")
        box.addWidget(self.tensor_order_preview)
        self.tensor_order_choice.setCurrentText(_TENSOR_ORDER_DEFAULT_LABEL)

        box.addWidget(_hline())
        box.addWidget(
            QLabel(
                "Each file is matched by its name pattern; edit a pattern when your files "
                "are named differently."
            )
        )

        # One grid for every row, so the columns line up. Every role's row is
        # built once and keeps its place; ``_refresh_fitted_panel`` hides only
        # the maps the ALPS method does not read, and greys out the rest of
        # what the run does not read. The page scrolls when the window is short.
        rows = QWidget()
        grid = QGridLayout(rows)
        grid.setContentsMargins(0, 0, 6, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(0)
        grid.setColumnStretch(_FITTED_COL_FILE, 1)
        grid.setColumnMinimumWidth(_FITTED_COL_RULE, 17)

        heading = QHBoxLayout()
        heading.addWidget(_column_heading("Name pattern"))
        heading.addStretch()
        reset = QLabel('<a href="#">Reset to defaults</a>')
        reset.setToolTip("Put every row's name pattern back to the pipeline's own file name.")
        reset.linkActivated.connect(lambda _: self._set_fitted_patterns(dict(DEFAULT_PATTERNS)))
        heading.addWidget(reset)
        grid.addLayout(heading, 0, _FITTED_COL_PATTERN)
        file_heading = _column_heading("File the run reads")
        file_heading.setToolTip("With a single subject, any file can also be picked by hand.")
        grid.addWidget(file_heading, 0, _FITTED_COL_FILE)
        grid.addWidget(_column_heading("Status"), 0, _FITTED_COL_STATUS)
        grid.setRowMinimumHeight(0, 22)

        grid_row = 1
        for title, hint, roles in _FITTED_SECTIONS:
            section = QLabel(f"<b>{title}</b>")
            grid.addWidget(section, grid_row, _FITTED_COL_LABEL, 1, 2, Qt.AlignBottom)
            hint_label = QLabel(hint)
            hint_label.setWordWrap(True)
            hint_label.setStyleSheet("color: gray;")
            grid.addWidget(
                hint_label,
                grid_row,
                _FITTED_COL_FILE,
                1,
                _FITTED_COL_STATUS - _FITTED_COL_FILE + 1,
                Qt.AlignBottom,
            )
            grid.setRowMinimumHeight(grid_row, 26)
            grid_row += 1
            for role in roles:
                self._build_fitted_row(grid, grid_row, role)
                grid_row += 2
        grid.setRowStretch(grid_row, 1)

        rule = QFrame()
        rule.setFrameShape(QFrame.VLine)
        rule.setFrameShadow(QFrame.Sunken)
        grid.addWidget(rule, 0, _FITTED_COL_RULE, grid_row, 1, Qt.AlignHCenter)

        # Full height, no scroll area of its own: the page scrolls instead, so the
        # grid is never squeezed to a few rows (PRD 0032).
        box.addWidget(rows, stretch=1)
        return group

    def _build_fitted_row(self, grid: QGridLayout, grid_row: int, role: str) -> None:
        """
        One role's row in the fitted-input table, and the detail line beneath it.

        Left of the rule: the role and the name pattern that finds its file in
        the folder. Right of it: the file itself, with Browse, Clear and status.
        """
        label = QLabel(ROLE_LABELS[role])
        # The row's height rides on a widget, so a hidden row gives its space up.
        label.setFixedHeight(_FITTED_ROW_HEIGHT)
        grid.addWidget(label, grid_row, _FITTED_COL_LABEL)
        pattern = QLineEdit(self.fitted_patterns[role])
        pattern.setFixedWidth(_FITTED_PATTERN_WIDTH)
        pattern.setPlaceholderText(DEFAULT_PATTERNS[role])
        pattern.setToolTip(
            "Name pattern: the file name looked for in each fitted-maps folder, as a glob "
            "relative to it (* matches anything). Emptied, it goes back to its default. "
            "Patterns are remembered between launches."
        )
        pattern.editingFinished.connect(lambda r=role: self._on_fitted_pattern_edited(r))
        grid.addWidget(pattern, grid_row, _FITTED_COL_PATTERN)
        counter = QLabel()
        counter.setToolTip(
            "In how many of the listed folders this name pattern matches exactly one file."
        )
        counter.setVisible(False)
        grid.addWidget(counter, grid_row, _FITTED_COL_COUNTER)
        edit = QLineEdit()
        edit.editingFinished.connect(lambda r=role: self._on_fitted_path_edited(r))
        grid.addWidget(edit, grid_row, _FITTED_COL_FILE)
        browse = QPushButton("Browse...")
        browse.setToolTip(
            "Pick this one file by hand. It is kept when the folder or the name pattern changes."
        )
        browse.clicked.connect(lambda _=False, r=role: self._browse_fitted_file(r))
        grid.addWidget(browse, grid_row, _FITTED_COL_BROWSE)
        clear = QPushButton("Clear")
        clear.setToolTip("Empty this row. The next Re-check may fill it again.")
        clear.clicked.connect(lambda _=False, r=role: self._clear_fitted_row(r))
        clear.setFixedWidth(60)
        grid.addWidget(clear, grid_row, _FITTED_COL_CLEAR)
        status = QLabel()
        status.setTextFormat(Qt.RichText)
        status.setFixedWidth(_FITTED_STATUS_WIDTH)
        grid.addWidget(status, grid_row, _FITTED_COL_STATUS)

        detail = QLabel()
        detail.setWordWrap(True)
        detail.setContentsMargins(0, 0, 0, 6)
        detail.setVisible(False)
        grid.addWidget(
            detail, grid_row + 1, _FITTED_COL_FILE, 1, _FITTED_COL_STATUS - _FITTED_COL_FILE + 1
        )

        self.fitted_row_widgets[role] = _FittedRowWidgets(
            label, pattern, counter, edit, browse, clear, status, detail
        )

    def _fitted_row_path(self, role: str) -> str:
        return next(row.path for row in self.fitted_rows if row.role == role)

    def _add_fitted_folder(self) -> None:
        """
        Pick a folder and add the subject folders it stands for to the list.

        Which folders those are is the engine's ``expand_fitted_folders``;
        which of them join the list, or why none does, is
        ``form_model.add_fitted_folders``.
        """
        user_config = get_user_config()
        initial_dir = user_config.get_initial_dir(UserConfig.KEY_SUBJECT_FOLDER)
        path = QFileDialog.getExistingDirectory(self, "Add Fitted-Maps Folder", initial_dir)
        if not path:
            return
        user_config.set_from_path(UserConfig.KEY_SUBJECT_FOLDER, path)
        picked = expand_fitted_folders(_typed_path(path), self.fitted_patterns)
        add = add_fitted_folders(self._form_state(), picked)
        if add.refusal:
            QMessageBox.warning(self, "Folder Not Added", add.refusal)
            return
        if not add.paths:
            return
        # Every folder, not only the new ones: a list that grows to two starts
        # reading the first folder's own check, which must not be an old one.
        listed = [folder.path for folder in self.fitted_folders]
        self.fitted_folders = self._check_fitted_folders([*listed, *add.paths])
        self.fitted_rows = rows_for_folders(self.fitted_rows, self.fitted_folders)
        form_state = self._form_state()
        self.selected_fitted_folder = folder_selected_after_add(
            form_state, self._fitted_start(form_state)
        )
        self._log(f"Added {len(add.paths)} fitted-maps folder(s) from {path}")
        self._update_run_button_state()

    def _update_fitted_list_buttons(self) -> None:
        """Enable Remove only while a folder is selected."""
        selected = bool(self.fitted_folders_tree.selectedItems())
        self.remove_fitted_btn.setEnabled(selected)
        self.remove_fitted_action.setEnabled(selected)

    def _remove_selected_fitted_folders(self) -> None:
        """Take the selected folders off the list."""
        tree = self.fitted_folders_tree
        positions = {tree.indexOfTopLevelItem(item) for item in tree.selectedItems()}
        if not positions:
            return
        self.selected_fitted_folder = folder_selected_after_remove(self._form_state(), positions)
        self.fitted_folders = remove_fitted_folders(self.fitted_folders, positions)
        self.fitted_rows = rows_for_folders(self.fitted_rows, self.fitted_folders)
        tree.clearSelection()
        self._update_run_button_state()

    def _on_fitted_folder_selected(self, item: QTreeWidgetItem | None) -> None:
        """Show the clicked folder's files in the role table."""
        if item is None:
            return
        self.selected_fitted_folder = self.fitted_folders_tree.indexOfTopLevelItem(item)
        self._update_run_button_state()

    def _on_fitted_pattern_edited(self, role: str) -> None:
        """Take a name pattern typed into a row; a blanked one goes back to its default."""
        text = self.fitted_row_widgets[role].pattern.text()
        self._set_fitted_patterns(with_fitted_pattern(self.fitted_patterns, role, text))

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        """Take a name pattern still being typed, so it is remembered too."""
        patterns = self.fitted_patterns
        for role, widgets in self.fitted_row_widgets.items():
            patterns = with_fitted_pattern(patterns, role, widgets.pattern.text())
        self._set_fitted_patterns(patterns)
        super().closeEvent(event)

    def _set_fitted_patterns(self, patterns: dict[str, str]) -> None:
        """
        Adopt ``patterns``, remember them, and search again for each role whose
        pattern changed.

        Every listed folder is checked again, and of the rows only those roles
        (``form_model.changed_pattern_roles``) take what the first folder now
        holds: every other row keeps what it has, a cleared one staying empty.
        A row picked by hand is ``form_model.merge_discovery``'s to keep.
        """
        changed = changed_pattern_roles(self.fitted_patterns, patterns)
        self.fitted_patterns = patterns
        for role, widgets in self.fitted_row_widgets.items():
            if widgets.pattern.text() != patterns[role]:
                widgets.pattern.setText(patterns[role])
        if not changed:
            return
        save_fitted_patterns(self._settings, patterns)
        self._recheck_fitted_folders(roles=changed)

    def _browse_fitted_file(self, role: str) -> None:
        """Pick one role's file by hand."""
        current = self._fitted_row_path(role)
        initial_dir = (
            os.path.dirname(current)
            or (self.fitted_folders[0].path if self.fitted_folders else "")
            or get_user_config().get_initial_dir(UserConfig.KEY_SUBJECT_FOLDER)
        )
        path, _ = QFileDialog.getOpenFileName(
            self, f"Select {ROLE_LABELS[role]}", initial_dir, "All files (*)"
        )
        if path:
            self.fitted_rows = pick_fitted_file(self.fitted_rows, role, path)
            self._update_run_button_state()

    def _clear_fitted_row(self, role: str) -> None:
        """
        Empty one row, hand-picked or discovered.

        Discovery is not run again here: the row stays empty until the next
        Re-check, which may fill it.
        """
        self.fitted_rows = clear_fitted_row(self.fitted_rows, role)
        self._update_run_button_state()

    def _on_fitted_path_edited(self, role: str) -> None:
        """A path typed into a row is picked by hand; an emptied field clears the row."""
        text = self.fitted_row_widgets[role].edit.text().strip()
        if text == self._fitted_row_path(role):
            return
        if text:
            self.fitted_rows = pick_fitted_file(self.fitted_rows, role, _typed_path(text))
            self._update_run_button_state()
        else:
            self._clear_fitted_row(role)

    def _on_tensor_order_change(self, _label: str = "") -> None:
        """Preview the chosen tensor order beneath the switch."""
        self.tensor_order_preview.setText(_TENSOR_ORDER_PREVIEWS[self._tensor_order()])

    def _on_start_from_change(self):
        """Swap Data Input's input section and the sidebar for the chosen start point."""
        fitted = self._start_from() == config.START_FROM_FITTED
        for widget in self._raw_only_widgets:
            widget.setVisible(not fitted)
        self.fitted_group.setVisible(fitted)
        self._apply_mode_pages()
        self._update_run_button_state()

    def _refresh_fitted_panel(
        self, form_state: FormState, subjects: list[SubjectFiles], fitted: FittedStart | None
    ) -> None:
        """Redraw the folder list, the subject id and the fitted-input rows from ``form_model``."""
        if not is_fitted(form_state):
            return
        tree = self.fitted_folders_tree
        folder_views = fitted_folder_views(form_state, fitted)
        issue_bg = QBrush(QColor(_FOLDER_ISSUE_BG))
        # Redrawing the list must not read as the user picking a folder.
        tree.blockSignals(True)
        try:
            while tree.topLevelItemCount() > len(folder_views):
                tree.takeTopLevelItem(tree.topLevelItemCount() - 1)
            for row, folder_view in enumerate(folder_views):
                item = tree.topLevelItem(row) or QTreeWidgetItem(tree)
                for column, text in enumerate(
                    (folder_view.subject_id, folder_view.folder, folder_view.status)
                ):
                    item.setText(column, text)
                    item.setBackground(column, QBrush() if folder_view.ok else issue_bg)
                item.setToolTip(1, folder_view.folder)
            selected = tree.topLevelItem(shown_fitted_folder(form_state))
            # A Remove clears the selection but may leave the shown folder
            # current, so the highlight is restored as well as the current row.
            if selected is not None and (
                tree.currentItem() is not selected or not selected.isSelected()
            ):
                tree.setCurrentItem(selected)
        finally:
            tree.blockSignals(False)
        if has_several_folders(form_state):
            subject_text = (
                f"{len(subjects)} subjects, one per folder. The rows show the selected folder."
            )
        elif subjects:
            subject_text = f"Subject ID: {subjects[0].subject_id} (from the FA map's folder)"
        else:
            subject_text = "Subject ID: named by the FA map's folder, once one is chosen."
        self.fitted_subject_label.setText(subject_text)
        by_hand = can_pick_fitted_by_hand(form_state)
        views = {view.role: view for view in fitted_row_views(form_state, fitted)}
        counters = fitted_match_counters(form_state)
        for role, widgets in self.fitted_row_widgets.items():
            match_counter = counters.get(role)
            widgets.counter.setVisible(match_counter is not None)
            if match_counter is not None:
                widgets.counter.setText(match_counter.text)
                incomplete = match_counter.incomplete
                color = _COUNTER_INCOMPLETE_COLOR if incomplete else _COUNTER_COMPLETE_COLOR
                widgets.counter.setStyleSheet(f"color: {color};")
            view = views.get(role)
            for widget in widgets.row:
                widget.setVisible(view is not None)
            if view is None:
                widgets.detail.setVisible(False)
                continue
            for widget in widgets.inputs:
                widget.setEnabled(view.status != NOT_READ)
            # No folder is adjusted on its own: with two or more, a row's file
            # is only shown (PRD 0031 decision 10). Its name pattern stays live.
            for widget in (widgets.browse, widgets.clear):
                widget.setEnabled(by_hand and view.status != NOT_READ)
            widgets.edit.setReadOnly(not by_hand)
            if widgets.edit.text() != view.path:
                widgets.edit.setText(view.path)
            in_field = view.status in _FITTED_STATUS_IN_FIELD
            beneath = view.status in _FITTED_STATUS_BENEATH
            marker, color = _FITTED_ROW_STYLES[view.status]
            in_column = "" if in_field or beneath else html.escape(view.detail)
            widgets.status.setText(f"{marker} {in_column}".strip())
            widgets.status.setStyleSheet(f"color: {color};")
            placeholder = view.detail[:1].upper() + view.detail[1:] if in_field else ""
            widgets.edit.setPlaceholderText(placeholder)
            widgets.edit.setToolTip(placeholder)
            widgets.detail.setText(view.detail if beneath else "")
            widgets.detail.setStyleSheet(f"color: {color};")
            widgets.detail.setVisible(beneath)

    # --- Data-input handlers --------------------------------------------- #
    def _on_pe_auto_change(self):
        """Enable the PE combo only in manual mode."""
        self.pe_combo.setEnabled(not self.pe_auto_check.isChecked())

    def _on_readout_auto_change(self):
        """Enable the readout entry only in manual mode."""
        self.readout_spin.setEnabled(not self.readout_auto_check.isChecked())
        self._update_run_button_state()

    def _on_rpe_combo_change(self):
        """Update the RPE description label and the Run-button readiness."""
        scheme = self.rpe_combo.currentText()
        self.rpe_desc_label.setText(config.RPE_SCHEMES.get(scheme, ""))
        # Readiness depends on the scheme: 'pair' needs a reverse-PE image.
        self._update_run_button_state()

    def _on_synb0_toggle(self):
        """Handle the synB0-DISCO checkbox: switch mode-dependent nav entries, maybe warn."""
        if self.synb0_check.isChecked() and len(self.subject_files_list) > 1:
            QMessageBox.information(
                self,
                "synB0-DISCO Mode",
                "Note: The same synB0-DISCO output directory will be used\n"
                "for all subjects in the batch.\n\n"
                "Ensure the synB0 outputs are appropriate for all subjects.",
            )
        self._apply_mode_pages()
        self._update_run_button_state()

    def _on_roi_method_change(self):
        """Show the Adaptive Search Range group only for methods that use it.

        The envelope steers the joint pair search, which runs only in Adaptive
        and Both modes; Standard placement ignores it, so the group is hidden
        there to avoid implying it has an effect. Mirrors the established
        ``_on_synb0_toggle`` / ``_on_rpe_combo_change`` visibility idiom.
        """
        method = self.roi_method_choice.currentText()
        self.adaptive_search_group.setVisible(method in {"Adaptive", "Both"})

    def _add_subject_folder(self):
        """Add a folder and discover all DWI runs within it."""
        user_config = get_user_config()
        initial_dir = user_config.get_initial_dir(UserConfig.KEY_SUBJECT_FOLDER)
        folder = QFileDialog.getExistingDirectory(
            self, "Select Folder with Diffusion Data", initial_dir
        )
        if folder:
            user_config.set_from_path(UserConfig.KEY_SUBJECT_FOLDER, folder)
            self._discover_and_add_folder(folder)

    def _discover_and_add_folder(self, folder_path: str) -> int:
        """
        Discover all DWI runs in a folder and add each as a subject entry.

        If no DWI files are found directly in the selected folder, checks
        immediate subdirectories (subdir fallback). Returns the number of runs
        added. Mirrors the Tk adapter, including the synB0 batch warning on
        first crossing 1 -> multiple subjects.
        """
        try:
            discovered_runs = discover_with_subdir_fallback(folder_path, self.id_depth_spin.value())

            if not discovered_runs:
                QMessageBox.information(
                    self,
                    "No Data Found",
                    f"No diffusion data with matching bvec/bval files found in:\n{folder_path}\n\n"
                    "Also checked immediate subdirectories.",
                )
                return 0

            count_before = len(self.subject_files_list)
            new_runs = new_unique_runs(self.subject_files_list, discovered_runs)

            for subject_files in new_runs:
                QTreeWidgetItem(
                    self.subjects_tree,
                    [subject_files.subject_id, subject_files.folder_path, "", ""],
                )
                self.subject_files_list.append(subject_files)
                self._refresh_subject_files_columns(len(self.subject_files_list) - 1)

            added = len(new_runs)
            if added > 0:
                now_multiple = len(self.subject_files_list) > 1
                self._log(f"Added {added} diffusion run(s) from {folder_path}")
                self._reassign_subject_ids()
                self._update_run_button_state()

                if self.synb0_check.isChecked() and count_before <= 1 and now_multiple:
                    QMessageBox.information(
                        self,
                        "synB0-DISCO Mode",
                        "Note: The same synB0-DISCO output directory will be used\n"
                        "for all subjects in the batch.\n\n"
                        "Ensure the synB0 outputs are appropriate for all subjects.",
                    )

            return added

        except Exception as e:
            QMessageBox.warning(
                self,
                "Discovery Error",
                f"Could not process folder:\n{folder_path}\n\nError: {e}",
            )
            return 0

    def _refresh_subject_files_columns(self, row: int) -> None:
        """Show a subject's discovered files and reverse-PE image in its tree row."""
        item = self.subjects_tree.topLevelItem(row)
        if item is None or not 0 <= row < len(self.subject_files_list):
            return
        subject = self.subject_files_list[row]
        reverse_pe = subject.reverse_pe_path or ""
        item.setText(2, subject.get_files_summary())
        item.setText(3, os.path.basename(reverse_pe))
        item.setToolTip(3, reverse_pe)

    def _update_subject_list_buttons(self) -> None:
        """Enable each list action only when it has something to act on."""
        tree = self.subjects_tree
        rows = tree.topLevelItemCount()
        selected = bool(tree.selectedItems())
        self.remove_subjects_btn.setEnabled(selected)
        self.remove_subjects_action.setEnabled(selected)
        # A lone subject needs no selection: it is the one the image is for.
        rpe = selected or rows == 1
        self.set_rpe_btn.setEnabled(rpe)
        self.set_rpe_action.setEnabled(rpe)
        self.clear_subjects_btn.setEnabled(rows > 0)

    def _update_subject_id_hint(self) -> None:
        """Say what the ID depth names, with the first listed subject as example."""
        self.subject_id_hint.setText(
            _subject_id_hint(
                self.id_depth_spin.value(),
                self.subject_files_list[0].subject_id if self.subject_files_list else None,
            )
        )

    def _set_reverse_pe_for_selected(self):
        """Let the user choose the reverse-PE image of the selected subject(s)."""
        rows = sorted(
            self.subjects_tree.indexOfTopLevelItem(item)
            for item in self.subjects_tree.selectedItems()
        )
        # With a single subject listed there is nothing to disambiguate.
        if not rows and len(self.subject_files_list) == 1:
            rows = [0]
        if not rows:
            QMessageBox.information(
                self,
                "Set Reverse PE Image",
                "Select one or more subjects in the list first.",
            )
            return

        first = self.subject_files_list[rows[0]]
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Reverse Phase-Encoding Image",
            first.folder_path,
            "NIfTI images (*.nii *.nii.gz);;All files (*)",
        )
        if not path:
            return

        for row in rows:
            self.subject_files_list[row].reverse_pe_path = path
            self._refresh_subject_files_columns(row)
        self._log(f"Reverse PE image set for {len(rows)} subject(s): {path}")
        self._update_run_button_state()

    def _remove_selected_subjects(self):
        """Remove selected subjects from the list and the tree."""
        selected = self.subjects_tree.selectedItems()
        if not selected:
            return

        indices = sorted(
            (self.subjects_tree.indexOfTopLevelItem(item) for item in selected),
            reverse=True,
        )
        for idx in indices:
            if 0 <= idx < len(self.subject_files_list):
                del self.subject_files_list[idx]
            self.subjects_tree.takeTopLevelItem(idx)

        self._reassign_subject_ids()
        self._update_run_button_state()

    def _on_id_depth_change(self):
        """Re-name every listed subject at the newly chosen depth."""
        self._reassign_subject_ids()
        self._update_run_button_state()

    def _reassign_subject_ids(self):
        """
        Re-derive the subject ids for the current list and show them in the tree.

        Ids stay a pure function of (listed runs, depth), so this runs after any
        change to either rather than only on the spinner. One consequence is
        deliberate: removing one of a folder's several runs re-names the
        survivor to the folder itself, because a folder holding a single run
        *is* that subject. Deriving the column any other way would let it show
        ids that discovery would never produce.
        """
        assign_subject_ids(self.subject_files_list, self.id_depth_spin.value())
        for row, subject in enumerate(self.subject_files_list):
            item = self.subjects_tree.topLevelItem(row)
            if item is not None:
                item.setText(0, subject.subject_id)

    def _clear_all_subjects(self):
        """Clear all subjects from the list (with confirmation)."""
        if not self.subject_files_list:
            return
        reply = QMessageBox.question(
            self,
            "Confirm",
            "Clear all subjects from the list?",
        )
        if reply == QMessageBox.Yes:
            self.subject_files_list.clear()
            self.subjects_tree.clear()
            self._update_run_button_state()

    def _browse_output_dir(self):
        """Open a directory browser for the output directory."""
        user_config = get_user_config()
        initial_dir = user_config.get_initial_dir(UserConfig.KEY_OUTPUT_DIR)
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory", initial_dir)
        if path:
            self.output_dir_edit.setText(path)
            user_config.set_from_path(UserConfig.KEY_OUTPUT_DIR, path)

    def _on_staging_toggle(self):
        """Enable the staging directory controls only when staging is on."""
        enabled = self.staging_enabled_check.isChecked()
        self.staging_dir_edit.setEnabled(enabled)
        self.staging_dir_browse_btn.setEnabled(enabled)

    def _browse_staging_dir(self):
        """Open a directory browser for the staging directory."""
        path = QFileDialog.getExistingDirectory(self, "Select Staging Directory")
        if path:
            self.staging_dir_edit.setText(path)

    # ------------------------------------------------------------------ #
    # Shared CLI-option-row builder (Decision 9)
    # ------------------------------------------------------------------ #
    def _cli_header(self, grid: QGridLayout):
        """Add the aligned 5-column header + separator to a CLI-options grid."""
        grid.addWidget(_bold(QLabel("Option")), 0, 1, Qt.AlignLeft)
        grid.addWidget(_bold(QLabel("Value")), 0, 2, Qt.AlignLeft)
        grid.addWidget(_bold(QLabel("Description")), 0, 4, Qt.AlignLeft)
        grid.addWidget(_hline(), 1, 0, 1, 5)

    def add_cli_option_row(
        self,
        grid: QGridLayout,
        row: int,
        name: str,
        opt_type: str,
        description: str,
        stage_prefix: str,
        filetypes: list | None = None,
        choices: list | None = None,
    ) -> dict:
        """
        Populate one CLI-option row in a shared grid and return its handle.

        Five aligned columns (checkbox | name | value | Browse | description) in
        the caller's single grid, so columns line up across the header and every
        row (Decision 9). The handle exposes ``is_enabled()``/``value()`` (value
        always a string; int coercion stays in the model) and is registered under
        ``cli_option_rows[stage_prefix][name]`` — the Qt twin of
        ``cli_option_vars``.
        """
        self.cli_option_rows.setdefault(stage_prefix, {})

        checkbox = QCheckBox()
        grid.addWidget(checkbox, row, 0, Qt.AlignLeft)
        grid.addWidget(QLabel(name), row, 1, Qt.AlignLeft)

        value_widget = None
        browse_btn = None

        if opt_type == "flag":
            pass  # flags have no value widget
        elif opt_type == "choice" and choices:
            value_widget = QComboBox()
            value_widget.addItems(choices)
            value_widget.setEnabled(False)
            grid.addWidget(value_widget, row, 2, Qt.AlignLeft)
        elif opt_type in ("file", "dir", "output", "prefix"):
            value_widget = QLineEdit()
            value_widget.setEnabled(False)
            grid.addWidget(value_widget, row, 2)
            browse_btn = QPushButton("Browse...")
            browse_btn.setEnabled(False)
            if opt_type in ("file", "prefix"):
                browse_btn.clicked.connect(
                    lambda _c=False, v=value_widget, ft=filetypes: self._browse_cli_file(v, ft)
                )
            elif opt_type == "dir":
                browse_btn.clicked.connect(lambda _c=False, v=value_widget: self._browse_cli_dir(v))
            elif opt_type == "output":
                browse_btn.clicked.connect(
                    lambda _c=False, v=value_widget, ft=filetypes: self._browse_cli_save(
                        v, ft or config.NIFTI_FILETYPES
                    )
                )
            grid.addWidget(browse_btn, row, 3)
        else:
            value_widget = QLineEdit()
            value_widget.setEnabled(False)
            grid.addWidget(value_widget, row, 2, Qt.AlignLeft)

        desc_label = QLabel(description)
        desc_label.setStyleSheet("color: gray;")
        grid.addWidget(desc_label, row, 4, Qt.AlignLeft)

        def on_toggle(checked, vw=value_widget, bb=browse_btn):
            if vw is not None:
                vw.setEnabled(checked)
            if bb is not None:
                bb.setEnabled(checked)

        checkbox.toggled.connect(on_toggle)

        def value_getter(vw=value_widget):
            if vw is None:
                return ""
            if isinstance(vw, QComboBox):
                return vw.currentText()
            return vw.text()

        handle = {
            "checkbox": checkbox,
            "value_widget": value_widget,
            "browse_btn": browse_btn,
            "type": opt_type,
            "is_enabled": checkbox.isChecked,
            "value": value_getter,
        }
        self.cli_option_rows[stage_prefix][name] = handle
        return handle

    def _build_options_group(self, title, options, stage_prefix, resolver=None):
        """Build a titled group box holding a header + one CLI row per option."""
        group = QGroupBox(title)
        grid = QGridLayout(group)
        self._cli_header(grid)
        for i, (name, opt_type, desc, _default) in enumerate(options):
            filetypes, choices = resolver(name, opt_type) if resolver else (None, None)
            self.add_cli_option_row(
                grid, i + 2, name, opt_type, desc, stage_prefix, filetypes, choices
            )
        grid.setColumnStretch(2, 1)
        return group

    def _browse_cli_file(self, value_widget, filetypes):
        """Browse for a file and set the value widget."""
        user_config = get_user_config()
        initial_dir = user_config.get_initial_dir(UserConfig.KEY_CLI_FILE)
        path, _ = QFileDialog.getOpenFileName(
            self, "Select File", initial_dir, _qt_name_filter(filetypes)
        )
        if path:
            value_widget.setText(path)
            user_config.set_from_path(UserConfig.KEY_CLI_FILE, path)

    def _browse_cli_dir(self, value_widget):
        """Browse for a directory and set the value widget."""
        user_config = get_user_config()
        initial_dir = user_config.get_initial_dir(UserConfig.KEY_CLI_DIR)
        path = QFileDialog.getExistingDirectory(self, "Select Directory", initial_dir)
        if path:
            value_widget.setText(path)
            user_config.set_from_path(UserConfig.KEY_CLI_DIR, path)

    def _browse_cli_save(self, value_widget, filetypes):
        """Browse for a save-file location and set the value widget."""
        user_config = get_user_config()
        initial_dir = user_config.get_initial_dir(UserConfig.KEY_CLI_SAVE)
        path, _ = QFileDialog.getSaveFileName(
            self, "Select Output File", initial_dir, _qt_name_filter(filetypes)
        )
        if path:
            value_widget.setText(path)
            user_config.set_from_path(UserConfig.KEY_CLI_SAVE, path)

    def _scroll_page(self, info_text: str):
        """A page with an info label above a vertical-scrolling content area."""
        page = QWidget()
        outer = QVBoxLayout(page)
        if info_text:
            info = QLabel(info_text)
            info.setWordWrap(True)
            outer.addWidget(info)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        scroll.setWidget(content)
        outer.addWidget(scroll, stretch=1)
        return page, content_layout

    # ------------------------------------------------------------------ #
    # CLI-row stage pages (c-i)
    # ------------------------------------------------------------------ #
    def _create_dwidenoise_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("Thermal noise removal using Marchenko-Pastur PCA denoising."))

        self.run_denoising_check = QCheckBox("Enable denoising (recommended)")
        self.run_denoising_check.setChecked(True)
        layout.addWidget(self.run_denoising_check)

        def resolver(name, t):
            if t == "file" and "mask" in name:
                return config.NIFTI_FILETYPES, None
            if t == "output":
                return config.NIFTI_FILETYPES, None
            if t == "choice" and name == "-datatype":
                return None, config.DWIDENOISE_DATATYPE_CHOICES
            if t == "choice" and name == "-estimator":
                return None, config.DWIDENOISE_ESTIMATOR_CHOICES
            return None, None

        layout.addWidget(
            self._build_options_group(
                "dwidenoise Options", config.DWIDENOISE_OPTIONS, "dwidenoise", resolver
            )
        )
        layout.addStretch()
        self._register_page("dwidenoise", page)

    def _create_mrdegibbs_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("Gibbs ringing artifact removal using local subvoxel-shifts."))

        self.run_degibbs_check = QCheckBox("Enable Gibbs ringing removal (recommended)")
        self.run_degibbs_check.setChecked(True)
        layout.addWidget(self.run_degibbs_check)

        layout.addWidget(
            self._build_options_group("mrdegibbs Options", config.MRDEGIBBS_OPTIONS, "mrdegibbs")
        )
        layout.addStretch()
        self._register_page("mrdegibbs", page)

    def _create_dwifslpreproc_page(self):
        page, content = self._scroll_page(
            "Configure optional CLI arguments for dwifslpreproc.\n"
            "Core parameters (PE direction, readout time, RPE scheme) are set in Data Input."
        )

        def resolver(name, t):
            if t == "file":
                if "mask" in name:
                    return config.NIFTI_FILETYPES, None
                if "json" in name:
                    return config.JSON_FILETYPES, None
                if "slspec" in name:
                    return [("Text files", "*.txt"), ("All files", "*.*")], None
            return None, None

        content.addWidget(
            self._build_options_group(
                "dwifslpreproc Options",
                config.DWIFSLPREPROC_OPTIONS,
                "dwifslpreproc",
                resolver,
            )
        )
        content.addStretch()
        self._register_page("dwifslpreproc", page)

    def _create_eddy_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(
            QLabel(
                "Configure FSL eddy for motion and distortion correction.\n"
                "Eddy will use the topup outputs from your synB0-DISCO run."
            )
        )

        def resolver(name, t):
            if name == "slm":
                return None, config.SYNB0_EDDY_SLM_CHOICES
            return None, None

        layout.addWidget(
            self._build_options_group(
                "Eddy Options", config.SYNB0_EDDY_OPTIONS, "synb0_eddy", resolver
            )
        )
        layout.addStretch()

        # Pre-enable repol (recommended), mirroring the Tk default.
        repol = self.cli_option_rows.get("synb0_eddy", {}).get("repol")
        if repol:
            repol["checkbox"].setChecked(True)

        self._register_page("eddy", page)

    def _create_dwi2tensor_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(
            QLabel(
                "Configure optional CLI arguments for dwi2tensor (DTI fitting).\n"
                "The diffusion tensor will be computed from the preprocessed diffusion data."
            )
        )

        def resolver(name, t):
            if t == "file" and "mask" in name:
                return config.NIFTI_FILETYPES, None
            if t == "output":
                return config.NIFTI_FILETYPES, None
            return None, None

        layout.addWidget(
            self._build_options_group(
                "dwi2tensor Options", config.DWI2TENSOR_OPTIONS, "dwi2tensor", resolver
            )
        )
        layout.addStretch()
        self._register_page("dwi2tensor", page)

    def _create_tensor2metric_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(
            QLabel(
                "Configure optional CLI arguments for tensor2metric (metric extraction).\n"
                "FA and V1 are always computed (required for ALPS analysis).\n"
                "Additional metrics can be enabled below."
            )
        )

        def resolver(name, t):
            if t == "file" and "mask" in name:
                return config.NIFTI_FILETYPES, None
            if t == "output":
                return config.NIFTI_FILETYPES, None
            if t == "choice" and name == "-modulate":
                return None, config.TENSOR2METRIC_MODULATE_CHOICES
            return None, None

        layout.addWidget(
            self._build_options_group(
                "tensor2metric Options",
                config.TENSOR2METRIC_OPTIONS,
                "tensor2metric",
                resolver,
            )
        )
        layout.addStretch()
        self._register_page("tensor2metric", page)

    def _create_registration_page(self):
        page, content = self._scroll_page(
            "Configure parameters for FA-to-template registration.\n"
            "This step registers the subject FA map to the JHU-ICBM template\n"
            "using dwi2mask for brain extraction and FSL tools (FLIRT/FNIRT) for registration."
        )

        # Brain extraction (dwi2mask) info panel — static text, no options.
        dwi2mask_group = QGroupBox("Brain Extraction (dwi2mask)")
        dwi2mask_layout = QVBoxLayout(dwi2mask_group)
        dwi2mask_info = QLabel(
            "Brain extraction is performed automatically using MRtrix3's dwi2mask.\n"
            "This method extracts a brain mask directly from the preprocessed diffusion data,\n"
            "which is more reliable for diffusion images than traditional T1-based methods.\n\n"
            "The brain mask is then applied to the FA map before registration."
        )
        dwi2mask_layout.addWidget(dwi2mask_info)
        details = QGridLayout()
        details.addWidget(_bold(QLabel("Input:")), 0, 0, Qt.AlignLeft)
        details.addWidget(
            QLabel("Preprocessed diffusion data with bvecs/bvals"), 0, 1, Qt.AlignLeft
        )
        details.addWidget(_bold(QLabel("Output:")), 1, 0, Qt.AlignLeft)
        details.addWidget(QLabel("Binary brain mask applied to FA"), 1, 1, Qt.AlignLeft)
        details.addWidget(_bold(QLabel("Validation:")), 2, 0, Qt.AlignLeft)
        details.addWidget(
            QLabel("Pipeline fails if no b0 volumes found in the diffusion data"),
            2,
            1,
            Qt.AlignLeft,
        )
        details.setColumnStretch(1, 1)
        dwi2mask_layout.addLayout(details)
        content.addWidget(dwi2mask_group)

        def flirt_resolver(name, t):
            if name == "-dof":
                return None, config.FLIRT_DOF_CHOICES
            if name == "-cost":
                return None, config.FLIRT_COST_CHOICES
            if name == "-interp":
                return None, config.FLIRT_INTERP_CHOICES
            return None, None

        content.addWidget(
            self._build_options_group(
                "FLIRT (Linear Registration)", config.FLIRT_OPTIONS, "flirt", flirt_resolver
            )
        )

        def fnirt_resolver(name, t):
            if name == "--intmod":
                return None, config.FNIRT_INTMOD_CHOICES
            return None, None

        content.addWidget(
            self._build_options_group(
                "FNIRT (Non-linear Registration)",
                config.FNIRT_OPTIONS,
                "fnirt",
                fnirt_resolver,
            )
        )
        content.addStretch()
        self._register_page("registration", page)

    # ------------------------------------------------------------------ #
    # Bespoke stage pages (c-ii)
    # ------------------------------------------------------------------ #
    def _create_synb0_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(
            QLabel(
                "synB0-DISCO must be run externally before using this pipeline.\n"
                "Please provide the path to your synB0-DISCO OUTPUTS directory.\n\n"
                "Required files in the OUTPUTS directory:\n"
                "  - topup_fieldcoef.nii.gz\n"
                "  - topup_movpar.txt\n"
                "  - acqparams.txt (in OUTPUTS or ../INPUTS/)"
            )
        )

        output_group = QGroupBox("synB0-DISCO Output Directory")
        out = QGridLayout(output_group)
        out.addWidget(QLabel("OUTPUTS Directory:"), 0, 0, Qt.AlignLeft)
        self.synb0_output_dir_edit = QLineEdit()
        self.synb0_output_dir_edit.textChanged.connect(self._update_run_button_state)
        out.addWidget(self.synb0_output_dir_edit, 0, 1)
        synb0_browse = QPushButton("Browse...")
        synb0_browse.clicked.connect(self._browse_synb0_output_dir)
        out.addWidget(synb0_browse, 0, 2)
        out.setColumnStretch(1, 1)
        self.synb0_validation_label = QLabel("")
        self.synb0_validation_label.setStyleSheet("color: gray;")
        out.addWidget(self.synb0_validation_label, 1, 0, 1, 3, Qt.AlignLeft)
        layout.addWidget(output_group)

        how_group = QGroupBox("How to Run synB0-DISCO")
        how_layout = QVBoxLayout(how_group)
        how_text = QLabel(
            "Run synB0-DISCO using Docker or Singularity:\n\n"
            "docker run --rm -v /path/to/INPUTS:/INPUTS -v /path/to/OUTPUTS:/OUTPUTS \\\n"
            "    -v /path/to/license.txt:/extra/freesurfer/license.txt \\\n"
            "    leonyichencai/synb0-disco:v3.1\n\n"
            "Required INPUTS:\n"
            "  - b0.nii.gz: mean b0 image (3D)\n"
            "  - T1.nii.gz: T1-weighted image\n"
            "  - acqparams.txt: acquisition parameters file"
        )
        how_text.setStyleSheet("font-family: monospace;")
        how_layout.addWidget(how_text)
        layout.addWidget(how_group)
        layout.addStretch()

        self._register_page("synb0", page)

    def _browse_synb0_output_dir(self):
        """Browse for the synB0-DISCO OUTPUTS directory and validate it."""
        user_config = get_user_config()
        initial_dir = user_config.get_initial_dir(UserConfig.KEY_SYNB0_OUTPUT_DIR)
        path = QFileDialog.getExistingDirectory(
            self, "Select synB0-DISCO OUTPUTS Directory", initial_dir
        )
        if path:
            self.synb0_output_dir_edit.setText(path)
            user_config.set_from_path(UserConfig.KEY_SYNB0_OUTPUT_DIR, path)
            self._validate_synb0_output_dir(path)

    def _validate_synb0_output_dir(self, path):
        """Validate the synB0 OUTPUTS directory contents and show the result."""
        ok, missing = validate_synb0_output_dir(path)
        if not ok:
            self.synb0_validation_label.setText(f"Missing: {', '.join(missing)}")
            self.synb0_validation_label.setStyleSheet("color: red;")
        else:
            self.synb0_validation_label.setText("All required files found")
            self.synb0_validation_label.setStyleSheet("color: green;")

    def _create_roi_page(self):
        """ROI Placement page: the method choices on the left, the ROI shapes and their preview right.

        Left column decides what the run computes (ALPS method, ROI method and,
        under it, the adaptive search it unlocks). Right column decides what each
        ROI looks like, with the preview directly under the editor that drives it.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        intro = QLabel("Choose how ALPS is calculated and how the ROIs are placed.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        columns = QHBoxLayout()
        layout.addLayout(columns, 1)
        left = QVBoxLayout()
        right = QVBoxLayout()
        columns.addLayout(left, 1)
        columns.addLayout(right, 1)

        left.addWidget(self._build_roi_method_group())
        left.addStretch()

        right.addWidget(self._build_roi_shapes_group())
        # The shape preview follows the editor's draft, live. Connected after the
        # editor's own handlers so a kind change is re-ranged before it is drawn.
        self.shape_preview = ShapePreviewPanel()
        right.addWidget(self.shape_preview, 1)
        self.roi_kind_combo.currentIndexChanged.connect(self._refresh_shape_preview)
        self.roi_size_spin.valueChanged.connect(self._refresh_shape_preview)
        self._refresh_shape_preview()

        self._register_page("roi", page)

    def _build_roi_method_group(self) -> QGroupBox:
        """ALPS method, ROI method, and the adaptive search nested under the latter."""
        group = QGroupBox("Method")
        box = QVBoxLayout(group)
        box.setSpacing(4)

        box.addWidget(QLabel("ALPS method"))
        self.alps_method_choice = _SegmentedChoice(config.ALPS_METHODS)
        box.addWidget(self.alps_method_choice)
        alps_desc = self._hint_label()
        alps_desc.setTextFormat(Qt.RichText)  # the hint carries a typeset equation
        box.addWidget(alps_desc)
        self.alps_method_choice.currentTextChanged.connect(
            lambda m: alps_desc.setText(_ALPS_METHOD_HINTS[m])
        )
        self.alps_method_choice.setCurrentText(config.DEFAULT_ALPS_METHOD)
        # The ALPS method decides which fitted maps an ROI-only run requires.
        # Every folder is checked again for them.
        self.alps_method_choice.currentTextChanged.connect(
            lambda _: self._recheck_fitted_folders(roles=())
        )
        box.addSpacing(12)

        box.addWidget(QLabel("ROI method"))
        # Shown in run order (Standard runs first), not the constant's order.
        self.roi_method_choice = _SegmentedChoice(
            sorted(config.ROI_METHOD_OPTIONS, key=list(_ROI_METHOD_HINTS).index)
        )
        box.addWidget(self.roi_method_choice)
        roi_desc = self._hint_label()
        box.addWidget(roi_desc)
        self.roi_method_choice.currentTextChanged.connect(
            lambda m: roi_desc.setText(_ROI_METHOD_HINTS[m])
        )
        self.roi_method_choice.currentTextChanged.connect(self._on_roi_method_change)
        box.addSpacing(8)

        # Adaptive search envelope — five bounded spin boxes seeded from the
        # AdaptiveSearchConfig defaults (PRD 0023), nested under the ROI method
        # because only Adaptive / Both use it. Laid out as the two concepts it
        # holds: how far each ROI may move, and how far the pair may disagree.
        low, high = config.ADAPTIVE_SEARCH_RANGE
        defaults = config.AdaptiveSearchConfig()
        self.adaptive_search_group = QGroupBox("Adaptive search range (\u00b1 voxels)")
        grid = QGridLayout(self.adaptive_search_group)
        self.adaptive_search_spins: dict[str, QSpinBox] = {}
        rows = [
            (
                "Search window",
                "How far each ROI may move from its template position",
                [
                    ("X", "search_x", defaults.search_x),
                    ("Y", "search_y", defaults.search_y),
                    ("Z", "search_z", defaults.search_z),
                ],
            ),
            (
                "Pair offset",
                "How far the association ROI may sit from the projection ROI",
                [
                    ("Y", "max_pair_y_offset", defaults.max_pair_y_offset),
                    ("Z", "max_pair_z_offset", defaults.max_pair_z_offset),
                ],
            ),
        ]
        # Fixed axis columns (X=1, Y=2, Z=3) so the pair-offset Y and Z sit
        # under the search-window Y and Z.
        axis_column = {"X": 1, "Y": 2, "Z": 3}
        for row, (label, tip, fields) in enumerate(rows):
            row_label = QLabel(label)
            row_label.setToolTip(tip)
            grid.addWidget(row_label, row, 0)
            for axis, field_name, default in fields:
                cell = QHBoxLayout()
                cell.setSpacing(4)
                cell.addWidget(QLabel(axis))
                spin = QSpinBox()
                spin.setRange(low, high)
                spin.setValue(default)
                spin.setToolTip(f"{tip} along {axis}")
                cell.addWidget(spin)
                grid.addLayout(cell, row, axis_column[axis])
                self.adaptive_search_spins[field_name] = spin
        grid.setColumnStretch(4, 1)
        box.addWidget(self.adaptive_search_group)

        # Set last: the handler above toggles the group built just now.
        self.roi_method_choice.setCurrentText(config.DEFAULT_ROI_METHOD)
        return group

    def _build_roi_shapes_group(self) -> QGroupBox:
        """The ROI shapes editor + list (PRD 0025) and the FA threshold voxel filter."""
        group = QGroupBox("ROI shapes")
        box = QVBoxLayout(group)

        # Editor row (kind, size, Add) over the ROI shapes list. Kinds, size keys
        # and ranges all come from the engine's ROI_SHAPE_SIZES, so the editor
        # cannot offer a size the engine rejects.
        editor_row = QHBoxLayout()
        self.roi_kind_combo = QComboBox()
        for kind in config.ROI_SHAPE_SIZES:
            self.roi_kind_combo.addItem(kind.capitalize(), kind)
        editor_row.addWidget(self.roi_kind_combo)
        self.roi_size_label = QLabel()
        editor_row.addWidget(self.roi_size_label)
        self.roi_size_spin = QDoubleSpinBox()
        self.roi_size_spin.setDecimals(1)
        self.roi_size_spin.setSingleStep(0.5)
        editor_row.addWidget(self.roi_size_spin)
        self.roi_add_btn = QPushButton("Add")
        editor_row.addWidget(self.roi_add_btn)
        editor_row.addStretch()
        box.addLayout(editor_row)

        box.addWidget(self._hint_label("The run places and reports every shape in this list."))
        self.roi_shapes_list = QListWidget()
        self.roi_shapes_list.setMinimumHeight(72)
        self.roi_shapes_list.setMaximumHeight(110)
        self.roi_shapes_list.setMaximumWidth(320)
        box.addWidget(self.roi_shapes_list)

        self.roi_kind_combo.currentIndexChanged.connect(self._on_roi_kind_change)
        self.roi_size_spin.valueChanged.connect(self._refresh_roi_add_state)
        self.roi_add_btn.clicked.connect(self._add_roi_shape)
        self.roi_shapes_list.itemClicked.connect(
            lambda item: self._load_roi_shape(item.data(Qt.UserRole))
        )
        self._on_roi_kind_change()
        self._refresh_roi_shapes_list()

        # FA threshold — bounded spin box (Decision 10).
        fa_row = QHBoxLayout()
        fa_row.addWidget(QLabel("FA threshold"))
        self.fa_threshold_spin = QDoubleSpinBox()
        self.fa_threshold_spin.setRange(0.0, 1.0)
        self.fa_threshold_spin.setSingleStep(0.05)
        self.fa_threshold_spin.setValue(config.FA_THRESHOLD)
        fa_row.addWidget(self.fa_threshold_spin)
        fa_row.addWidget(self._hint_label("ROI voxels below this FA are dropped (filters out CSF)"))
        fa_row.addStretch()
        box.addSpacing(6)
        box.addLayout(fa_row)
        return group

    @staticmethod
    def _hint_label(text: str = "") -> QLabel:
        """A grey, wrapping explanatory line under or beside a control."""
        label = QLabel(text)
        label.setStyleSheet("color: gray;")
        label.setWordWrap(True)
        return label

    # --- ROI shapes editor + list (PRD 0025) ----------------------------- #
    def _roi_draft(self) -> RoiShape:
        """The shape the editor row currently describes."""
        # Rounded to the spin box's one decimal so the draft compares equal to
        # the list entry it was added as.
        return RoiShape(self.roi_kind_combo.currentData(), round(self.roi_size_spin.value(), 1))

    def _on_roi_kind_change(self):
        """Re-label and re-range the size spin box for the chosen kind."""
        kind = self.roi_kind_combo.currentData()
        size_key, (low, high) = config.ROI_SHAPE_SIZES[kind]
        self.roi_size_label.setText(f"{size_key.capitalize()} (mm):")
        self.roi_size_spin.setRange(low, high)
        self.roi_size_spin.setValue(ROI_EDITOR_START_SIZES[kind])
        self._refresh_roi_add_state()

    def _refresh_roi_add_state(self):
        """Add is disabled while the draft is already in the list."""
        self.roi_add_btn.setEnabled(self._roi_draft() not in self.roi_shapes)

    def _refresh_roi_shapes_list(self):
        """Redraw the list rows (label + remove control) from ``self.roi_shapes``."""
        self.roi_shapes_list.clear()
        for shape in self.roi_shapes:
            item = QListWidgetItem(shape.label)
            item.setData(Qt.UserRole, shape)
            self.roi_shapes_list.addItem(item)
            # The row widget holds only the right-aligned remove button; the
            # rest is empty, so the label shows through and a click there still
            # reaches the list as a row click.
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 4, 0)
            row_layout.addStretch()
            remove_btn = QToolButton()
            remove_btn.setText("\u2715")
            remove_btn.setAutoRaise(True)
            remove_btn.setToolTip(f"Remove {shape.label}")
            remove_btn.clicked.connect(lambda _=False, s=shape: self._remove_roi_shape(s))
            row_layout.addWidget(remove_btn)
            item.setSizeHint(row.sizeHint())
            self.roi_shapes_list.setItemWidget(item, row)
        self._refresh_roi_add_state()

    def _add_roi_shape(self):
        """Append the editor's draft to the ROI shapes list."""
        draft = self._roi_draft()
        if draft in self.roi_shapes:
            return
        self.roi_shapes.append(draft)
        self._refresh_roi_shapes_list()
        self._update_run_button_state()

    def _remove_roi_shape(self, shape: RoiShape):
        """Drop one entry; an emptied list becomes a Run blocker."""
        self.roi_shapes.remove(shape)
        self._refresh_roi_shapes_list()
        self._update_run_button_state()

    def _refresh_shape_preview(self):
        """Redraw the shape preview from the editor's draft."""
        draft = self._roi_draft()
        self.shape_preview.set_inputs(kind=draft.kind, size_mm=draft.size_mm)

    def _load_roi_shape(self, shape: RoiShape):
        """Show a list row in the editor (there is no in-place edit)."""
        self.roi_kind_combo.setCurrentIndex(self.roi_kind_combo.findData(shape.kind))
        self.roi_size_spin.setValue(shape.size_mm)

    def _build_staging_group(self) -> QGroupBox:
        """
        Local staging: copy inputs to fast local disk before processing.

        A rarely touched run-placement setting (WSL2/VM), so it lives on Output
        Setup rather than crowding Data Input; the output directory, which
        readiness asks for, stays there (PRD 0032). Raw start point only.
        """
        group = QGroupBox("Local staging")
        out = QGridLayout(group)

        self.staging_enabled_check = QCheckBox("Stage files to local storage")
        self.staging_enabled_check.toggled.connect(self._on_staging_toggle)
        out.addWidget(self.staging_enabled_check, 0, 0, 1, 2, Qt.AlignLeft)
        staging_desc = QLabel(
            "Copy inputs to fast local disk before processing (recommended for WSL2/VM)"
        )
        staging_desc.setStyleSheet("color: gray;")
        out.addWidget(staging_desc, 1, 0, 1, 3, Qt.AlignLeft)

        out.addWidget(QLabel("Staging Directory:"), 2, 0, Qt.AlignLeft)
        self.staging_dir_edit = QLineEdit()
        self.staging_dir_edit.setEnabled(False)
        out.addWidget(self.staging_dir_edit, 2, 1)
        self.staging_dir_browse_btn = QPushButton("Browse...")
        self.staging_dir_browse_btn.setEnabled(False)
        self.staging_dir_browse_btn.clicked.connect(self._browse_staging_dir)
        out.addWidget(self.staging_dir_browse_btn, 2, 2)

        staging_note = QLabel("Leave empty to use system temp directory")
        staging_note.setStyleSheet("color: gray;")
        out.addWidget(staging_note, 3, 1, Qt.AlignLeft)
        out.setColumnStretch(1, 1)

        self._raw_only_widgets.append(group)
        return group

    def _create_output_setup_page(self):
        page, content = self._scroll_page(
            "Choose whether to stage inputs on local disk (full pipeline only) and which "
            "output files to keep.\n"
            "By default, all intermediate and final outputs are saved.\n"
            "Uncheck files you don't need to save disk space."
        )
        content.addWidget(self._build_staging_group())

        sections = [
            (
                "Preprocessing Outputs",
                [
                    (
                        "denoised_dwi",
                        "Denoised diffusion data",
                        "Diffusion data after thermal noise removal (dwidenoise)",
                    ),
                    (
                        "degibbs_dwi",
                        "Degibbs diffusion data",
                        "Diffusion data after Gibbs ringing removal (mrdegibbs)",
                    ),
                    (
                        "preprocessed_dwi",
                        "Preprocessed diffusion data",
                        "Final preprocessed diffusion data (dwifslpreproc)",
                    ),
                    (
                        "preprocessed_bvecs",
                        "Preprocessed bvecs/bvals",
                        "Corrected gradient directions and b-values",
                    ),
                ],
            ),
            (
                "DTI Outputs",
                [
                    ("tensor", "Diffusion Tensor", "Fitted diffusion tensor image"),
                    ("fa_map", "FA Map", "Fractional anisotropy map"),
                    (
                        "eigenvector_maps",
                        "Eigenvector/eigenvalue maps",
                        "V1, V2, V3, L1, L2, L3 maps",
                    ),
                ],
            ),
            (
                "Registration Outputs",
                [
                    (
                        "b0_image",
                        "Averaged B0 Image",
                        "Mean b0 image extracted from the diffusion data",
                    ),
                    ("brain_mask", "Brain Mask", "Brain mask from dwi2mask"),
                    ("fa_brain", "Skull-stripped FA", "FA image after brain mask application"),
                    ("affine_matrix", "Affine Matrix", "FLIRT linear transformation matrix"),
                    (
                        "warp_coefficients",
                        "Warp Coefficients",
                        "FNIRT non-linear warp coefficients",
                    ),
                    ("inverse_warp", "Inverse Warp", "Inverse warp for ROI transformation"),
                ],
            ),
            (
                "ROI & Results Outputs",
                [
                    ("roi_masks", "ROI Masks", "Spherical ROI masks in native space"),
                    ("log_file", "Processing Log", "Detailed log of pipeline execution"),
                ],
            ),
        ]
        for title, options in sections:
            group = QGroupBox(title)
            group_layout = QVBoxLayout(group)
            for key, display_name, description in options:
                row = QHBoxLayout()
                chk = QCheckBox(display_name)
                chk.setChecked(True)
                self.output_option_checks[key] = chk
                row.addWidget(chk)
                desc = QLabel(description)
                desc.setStyleSheet("color: gray;")
                row.addWidget(desc)
                row.addStretch()
                group_layout.addLayout(row)
            content.addWidget(group)

        btn_row = QHBoxLayout()
        select_all = QPushButton("Select All")
        select_all.clicked.connect(lambda: self._set_all_outputs(True))
        deselect_all = QPushButton("Deselect All")
        deselect_all.clicked.connect(lambda: self._set_all_outputs(False))
        btn_row.addWidget(select_all)
        btn_row.addWidget(deselect_all)
        btn_row.addStretch()
        content.addLayout(btn_row)

        note = QLabel("Note: The ALPS results CSV is always saved.")
        note.setStyleSheet("color: gray;")
        content.addWidget(note)

        content.addWidget(self._build_headless_group())
        content.addStretch()

        self._register_page("output_setup", page)

    def _build_headless_group(self) -> QGroupBox:
        """
        The "run this headlessly" section: export a protocol, copy the command.

        It lives on Output Setup because the output-retention checkboxes above
        are themselves protocol keys, so this is where the full analysis is
        finally pinned down.
        """
        group = QGroupBox("Run headlessly")
        layout = QVBoxLayout(group)

        blurb = QLabel(
            "Export this configuration as a protocol file, then run the same "
            "analysis from a terminal or a job script. The protocol carries the "
            "analysis only — no paths from this machine — so it can be committed "
            "beside your code or handed to a collaborator."
        )
        blurb.setWordWrap(True)
        layout.addWidget(blurb)

        row = QHBoxLayout()
        export_btn = QPushButton("Export Protocol…")
        export_btn.clicked.connect(self._export_protocol)
        row.addWidget(export_btn)
        row.addStretch()
        layout.addLayout(row)

        layout.addWidget(QLabel("Equivalent command:"))
        self.equivalent_command_field = QLineEdit()
        self.equivalent_command_field.setReadOnly(True)
        # Read-only but selectable and copyable — the point is to paste it into
        # a job script.
        self.equivalent_command_field.setStyleSheet("font-family: monospace;")
        layout.addWidget(self.equivalent_command_field)

        self._exported_protocol_path = ""
        self._refresh_equivalent_command()
        return group

    def _refresh_equivalent_command(self):
        """Re-render the copyable command from the paths currently in the form."""
        from ..cli.run import equivalent_command

        if not hasattr(self, "equivalent_command_field"):
            return

        folders = list(dict.fromkeys(s.folder_path for s in self.subject_files_list))
        # Read from the widgets, not a full form snapshot: this also runs while
        # the pages are still being built.
        fitted = self._start_from() == config.START_FROM_FITTED
        self.equivalent_command_field.setText(
            equivalent_command(
                folders,
                self.output_dir_edit.text(),
                getattr(self, "_exported_protocol_path", ""),
                # Without the depth the pasted command would re-derive different
                # subject ids than the ones on screen.
                self.id_depth_spin.value(),
                # The CLI takes one fitted-maps folder; a list of several has no
                # command yet, so it reads as the placeholder.
                fitted_dir=self._single_fitted_dir() if fitted else None,
                fitted_patterns=self.fitted_patterns,
                # Rows are picked by hand only while one folder is listed.
                fitted_files={row.role: row.path for row in self.fitted_rows if row.picked},
            )
        )

    def _single_fitted_dir(self) -> str:
        """The one listed fitted-maps folder, or nothing when the list holds none or several."""
        return self.fitted_folders[0].path if len(self.fitted_folders) == 1 else ""

    def _export_protocol(self):
        """Write the current form as a protocol file, through the engine's writer."""
        from ..processing.config_io import write_protocol

        user_config = get_user_config()
        initial_dir = user_config.get_initial_dir(UserConfig.KEY_CLI_SAVE)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Protocol",
            os.path.join(initial_dir or "", "study-protocol.json"),
            "JSON files (*.json);;All files (*)",
        )
        if not path:
            return

        # The single tested seam: widget values become domain values in
        # build_batch_state, exactly as they do on Run. The empty subject list is
        # deliberate — a protocol describes the analysis, not the cohort.
        config = build_batch_state(self._form_state(), []).config
        try:
            write_protocol(path, config)
        except OSError as e:
            QMessageBox.critical(self, "Export Failed", f"Could not write {path}:\n{e}")
            return

        user_config.set_from_path(UserConfig.KEY_CLI_SAVE, path)
        self._exported_protocol_path = path
        self._refresh_equivalent_command()
        QMessageBox.information(
            self,
            "Protocol Exported",
            f"Written to:\n{path}\n\nThe command below now references it.",
        )

    def _set_all_outputs(self, checked: bool):
        """Check or uncheck every output-retention checkbox."""
        for chk in self.output_option_checks.values():
            chk.setChecked(checked)

    def _create_results_page(self):
        page = QWidget()
        self.results_page_layout = QVBoxLayout(page)

        # Placeholder until a batch finishes; _show_batch_results replaces it.
        self.results_page_layout.addWidget(QLabel("No batch has run in this session."))
        self.results_page_layout.addStretch()

        self._register_page("results", page)

    def _create_results_viewing_page(self):
        """Build the docked results viewer as a resident page (PRD 0020)."""
        self.results_panel = ResultsViewerPanel()
        self._register_page("results_viewing", self.results_panel)

    def _open_results_viewer(self, output_folder: str | None = None):
        """Navigate to the docked "Results Viewing" page and load a folder in place.

        No subprocess: the viewer is an in-app resident page (PRD 0020). Switch
        to it first so the panel is visible before loading (the panel's initial
        fit reads the viewport size). Folder resolution is the explicit argument,
        else the current batch's output dir; with neither, the empty page shows.
        """
        self._show_page("results_viewing")

        if output_folder is None and self.batch_state:
            output_folder = self.batch_state.config.output_dir

        if output_folder:
            self.results_panel.load_folder(output_folder)

    # ------------------------------------------------------------------ #
    # Quality Report page (PRD 0022)
    # ------------------------------------------------------------------ #
    def _create_quality_report_page(self):
        """Build the resident Quality Report page: load folder -> shape -> subjects
        -> Generate -> grouped table, with an explicit Save-As.

        The GUI companion to ``--report``: same compute leaf, driven in-app over a
        chosen subject subset. Every widget is resident, so the loaded folder /
        shape / table persist across navigation (the model holds the folder; the
        widgets hold the rest — User Story 11).
        """
        page = QWidget()
        layout = QVBoxLayout(page)

        info = QLabel(
            "Review ROI placement quality metrics for a processed output folder. "
            "Pick an ROI shape, choose the subjects, and Generate — this reads the "
            "results and writes nothing until you Save. Cells outside the quality "
            "thresholds are highlighted for manual inspection."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # --- Load folder row ---------------------------------------------- #
        load_row = QHBoxLayout()
        load_btn = QPushButton("Load Folder...")
        load_btn.clicked.connect(self._qr_load_folder)
        load_row.addWidget(load_btn)
        self.qr_folder_label = QLabel("No folder loaded.")
        self.qr_folder_label.setStyleSheet("color: gray;")
        load_row.addWidget(self.qr_folder_label, stretch=1)
        layout.addLayout(load_row)

        # --- Shape dropdown ----------------------------------------------- #
        shape_row = QHBoxLayout()
        shape_row.addWidget(QLabel("ROI Shape:"))
        self.qr_shape_combo = QComboBox()
        self.qr_shape_combo.setEnabled(False)
        self.qr_shape_combo.currentIndexChanged.connect(self._qr_on_shape_changed)
        shape_row.addWidget(self.qr_shape_combo)
        shape_row.addStretch()
        layout.addLayout(shape_row)

        # --- Subject checkbox list ---------------------------------------- #
        subjects_group = QGroupBox("Subjects")
        subjects_layout = QVBoxLayout(subjects_group)
        select_row = QHBoxLayout()
        select_all = QPushButton("Select All")
        select_all.clicked.connect(lambda: self._qr_set_all_subjects(True))
        deselect_all = QPushButton("Deselect All")
        deselect_all.clicked.connect(lambda: self._qr_set_all_subjects(False))
        select_row.addWidget(select_all)
        select_row.addWidget(deselect_all)
        select_row.addStretch()
        subjects_layout.addLayout(select_row)

        subjects_scroll = QScrollArea()
        subjects_scroll.setWidgetResizable(True)
        subjects_scroll.setMaximumHeight(160)
        self.qr_subjects_container = QWidget()
        self.qr_subjects_layout = QVBoxLayout(self.qr_subjects_container)
        self.qr_subjects_layout.addStretch()
        subjects_scroll.setWidget(self.qr_subjects_container)
        subjects_layout.addWidget(subjects_scroll)
        layout.addWidget(subjects_group)

        # --- Action row --------------------------------------------------- #
        action_row = QHBoxLayout()
        self.qr_generate_btn = QPushButton("Generate")
        self.qr_generate_btn.clicked.connect(self._qr_generate)
        self.qr_generate_btn.setEnabled(False)
        action_row.addWidget(self.qr_generate_btn)
        self.qr_cancel_btn = QPushButton("Cancel")
        self.qr_cancel_btn.clicked.connect(self._qr_cancel)
        self.qr_cancel_btn.setEnabled(False)
        action_row.addWidget(self.qr_cancel_btn)
        self.qr_save_btn = QPushButton("Save report as CSV…")
        self.qr_save_btn.clicked.connect(self._qr_save_csv)
        self.qr_save_btn.setEnabled(False)
        action_row.addWidget(self.qr_save_btn)
        self.qr_progress_label = QLabel("")
        self.qr_progress_label.setStyleSheet("color: gray;")
        action_row.addWidget(self.qr_progress_label, stretch=1)
        layout.addLayout(action_row)

        # --- Grouped table ------------------------------------------------ #
        # Native headers hidden: the two-tier grouped header (a band per metric
        # group over its four ROI sub-columns) is drawn as two spanned in-body
        # rows, the on-screen twin of the CLI CSV's two header rows.
        self.qr_table = QTableWidget()
        self.qr_table.horizontalHeader().setVisible(False)
        self.qr_table.verticalHeader().setVisible(False)
        self.qr_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.qr_table, stretch=1)

        self._register_page("quality_report", page)

    # --- Load folder / shape / subject list ------------------------------ #
    def _qr_load_folder(self):
        """Select an output folder and scan it for ROI shapes (errors-as-data)."""
        user_config = get_user_config()
        initial_dir = user_config.get_initial_dir(UserConfig.KEY_OUTPUT_DIR)
        folder = QFileDialog.getExistingDirectory(self, "Select Output Directory", initial_dir)
        if not folder:
            return
        user_config.set_from_path(UserConfig.KEY_OUTPUT_DIR, folder)

        result = self.report_model.load_folder(folder)
        if isinstance(result, FolderScan):
            self.qr_folder_label.setText(str(result.folder))
            self.qr_folder_label.setStyleSheet("")
            self._qr_populate_shapes(result.shapes)
        else:
            self._qr_show_load_error(result)

    def _qr_show_load_error(self, error):
        """Explain a bad/empty folder rather than silently doing nothing."""
        messages = {
            "folder_missing": "That folder does not exist or is not a directory.",
            "no_shapes": (
                "No ROI shapes were found in this folder.\n\n"
                "Choose a processed output directory that contains ROI results."
            ),
        }
        QMessageBox.warning(
            self,
            "Cannot Load Folder",
            f"{messages.get(error.kind, 'Could not load the selected folder.')}\n\n{error.payload}",
        )

    def _qr_populate_shapes(self, shapes):
        """Fill the shape dropdown with ``(label, token)`` pairs and pick the first."""
        combo = self.qr_shape_combo
        combo.blockSignals(True)
        combo.clear()
        for token, label in shapes:
            combo.addItem(label, token)
        combo.setEnabled(True)
        combo.setCurrentIndex(0)
        combo.blockSignals(False)
        # Signals were blocked while filling; drive the first shape's list once.
        self._qr_on_shape_changed()

    def _qr_on_shape_changed(self):
        """Rebuild the subject list for the selected shape and invalidate the table.

        Changing shape is a fresh compute, so the shown table is cleared and Save
        disabled until the user Generates again."""
        token = self.qr_shape_combo.currentData()
        self._qr_clear_table()
        self.qr_view = None
        self.qr_save_btn.setEnabled(False)
        self.qr_progress_label.setText("")

        if token is None:
            self._qr_rebuild_subjects([])
            self.qr_generate_btn.setEnabled(False)
            return

        subjects = self.report_model.subjects_for_shape(token)
        self._qr_rebuild_subjects(subjects)
        self.qr_generate_btn.setEnabled(bool(subjects))

    def _qr_rebuild_subjects(self, subject_ids):
        """Replace the subject checkboxes (all checked) for the current shape."""
        # Remove existing checkboxes, keeping the trailing stretch (last item).
        while self.qr_subjects_layout.count() > 1:
            item = self.qr_subjects_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.qr_subject_checks = {}
        for sid in subject_ids:
            chk = QCheckBox(sid)
            chk.setChecked(True)
            self.qr_subject_checks[sid] = chk
            self.qr_subjects_layout.insertWidget(self.qr_subjects_layout.count() - 1, chk)

    def _qr_set_all_subjects(self, checked):
        """Check or uncheck every subject checkbox."""
        for chk in self.qr_subject_checks.values():
            chk.setChecked(checked)

    def _qr_checked_subjects(self):
        """The checked subject ids, in the shape's on-disk order."""
        return [sid for sid, chk in self.qr_subject_checks.items() if chk.isChecked()]

    # --- Generate / cancel (background worker) --------------------------- #
    def _qr_generate(self):
        """Start a background report over the checked subjects (read-only)."""
        token = self.qr_shape_combo.currentData()
        if token is None or self.report_model.folder is None:
            return
        subjects = self._qr_checked_subjects()
        if not subjects:
            QMessageBox.information(
                self,
                "No Subjects Selected",
                "Select at least one subject to generate a report.",
            )
            return

        self._qr_clear_table()
        self.qr_view = None
        self.qr_save_btn.setEnabled(False)
        self.qr_generate_btn.setEnabled(False)
        self.qr_cancel_btn.setEnabled(True)
        self.qr_cancel_btn.setText("Cancel")
        self.qr_shape_combo.setEnabled(False)
        self.qr_progress_label.setText("Starting…")

        self.qr_result_queue = queue.Queue()
        self.qr_cancel_event = threading.Event()
        self.qr_worker = ReportWorker(
            self.report_model.folder,
            token,
            subjects,
            self.qr_result_queue,
            self.qr_cancel_event,
        )
        self.qr_worker.start()
        QTimer.singleShot(100, self._qr_check_results)

    def _qr_cancel(self):
        """Signal cancellation; the worker stops before the next subject."""
        if self.qr_cancel_event is not None:
            self.qr_cancel_event.set()
        self.qr_cancel_btn.setEnabled(False)
        self.qr_cancel_btn.setText("Cancelling…")

    def _qr_check_results(self):
        """Poll the report queue (its own drain loop, mirroring ``_check_results``)."""
        self._qr_drain_queue()
        if self.qr_worker and self.qr_worker.is_alive():
            QTimer.singleShot(100, self._qr_check_results)
        else:
            # One more drain: the terminal message may land as the thread exits.
            self._qr_drain_queue()
            self._qr_on_worker_finished()

    def _qr_drain_queue(self):
        """Apply every currently-queued report message to the widgets."""
        if self.qr_result_queue is None:
            return
        try:
            while True:
                self._qr_handle_message(self.qr_result_queue.get_nowait())
        except queue.Empty:
            pass

    def _qr_handle_message(self, msg):
        """Translate one report-worker message into widget updates."""
        if isinstance(msg, ReportProgress):
            self.qr_progress_label.setText(
                f"Processing {msg.subject_id} ({msg.index + 1} of {msg.total})…"
            )
        elif isinstance(msg, ReportComplete):
            self.qr_view = build_quality_report_view(msg.shape_token, msg.subjects_data)
            self._qr_render_table(self.qr_view)
            n = len(self.qr_view.rows)
            noun = "subject" if n == 1 else "subjects"
            self.qr_progress_label.setText(f"Report ready — {n} {noun}.")
            self.qr_save_btn.setEnabled(n > 0)
        elif isinstance(msg, ReportError):
            QMessageBox.critical(
                self, "Report Error", f"Could not generate the report:\n\n{msg.message}"
            )
            self.qr_progress_label.setText("Report failed.")
        elif isinstance(msg, ReportCancelled):
            self._qr_clear_table()
            self.qr_view = None
            self.qr_progress_label.setText("Report cancelled.")

    def _qr_on_worker_finished(self):
        """Re-arm the controls after the report thread dies."""
        self.qr_worker = None
        self.qr_cancel_btn.setEnabled(False)
        self.qr_cancel_btn.setText("Cancel")
        self.qr_generate_btn.setEnabled(bool(self.qr_subject_checks))
        self.qr_shape_combo.setEnabled(self.qr_shape_combo.count() > 0)

    # --- Table + save ---------------------------------------------------- #
    def _qr_clear_table(self):
        """Empty the report table (spans included)."""
        self.qr_table.clearSpans()
        self.qr_table.clear()
        self.qr_table.setRowCount(0)
        self.qr_table.setColumnCount(0)

    def _qr_style_header_item(self, item):
        """Centre + embolden a header cell of the grouped table."""
        item.setTextAlignment(Qt.AlignCenter)
        font = item.font()
        font.setBold(True)
        item.setFont(font)

    def _qr_render_table(self, view: QualityReportView):
        """Render the view as a two-tier grouped table (group band over ROI cols).

        Row 0 is the metric-group band (each group cell spanning its four ROI
        sub-columns); row 1 is the ROI sub-column labels; the Subject header spans
        both. Data rows follow. Cells are the model's pre-formatted strings, so a
        LAB-only run's Radial-Asymmetry columns are simply blank.
        """
        table = self.qr_table
        groups = view.metric_groups
        roi_cols = view.roi_columns
        n_roi = len(roi_cols)
        n_cols = 1 + len(groups) * n_roi

        self._qr_clear_table()
        table.setColumnCount(n_cols)
        table.setRowCount(2 + len(view.rows))

        # Subject header spans both header rows in column 0.
        subject_hdr = QTableWidgetItem("Subject")
        self._qr_style_header_item(subject_hdr)
        table.setItem(0, 0, subject_hdr)
        table.setSpan(0, 0, 2, 1)
        table.setColumnWidth(0, 150)

        # Metric-group band (row 0) over its ROI sub-columns (row 1).
        for g, group_label in enumerate(groups):
            first_col = 1 + g * n_roi
            band = QTableWidgetItem(group_label)
            self._qr_style_header_item(band)
            table.setItem(0, first_col, band)
            table.setSpan(0, first_col, 1, n_roi)
            for r, roi_label in enumerate(roi_cols):
                sub = QTableWidgetItem(roi_label)
                self._qr_style_header_item(sub)
                table.setItem(1, first_col + r, sub)
                table.setColumnWidth(first_col + r, 85)

        # Data rows: subject id + the flattened formatted cells, with the
        # model's per-cell warning flags painted for at-a-glance QC.
        from PySide6.QtGui import QBrush, QColor

        warn_cell_bg = QBrush(QColor(_QR_WARN_CELL_BG))
        warn_cell_fg = QBrush(QColor(_QR_WARN_CELL_FG))
        warn_subject_bg = QBrush(QColor(_QR_WARN_SUBJECT_BG))
        for i, row in enumerate(view.rows):
            table_row = 2 + i
            sid_item = QTableWidgetItem(row.subject_id)
            if row.has_warning:
                sid_item.setBackground(warn_subject_bg)
            table.setItem(table_row, 0, sid_item)
            for k, cell in enumerate(row.cells):
                item = QTableWidgetItem(cell)
                item.setTextAlignment(Qt.AlignCenter)
                if row.warnings[k]:
                    item.setBackground(warn_cell_bg)
                    item.setForeground(warn_cell_fg)
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                table.setItem(table_row, 1 + k, item)

    def _qr_save_csv(self):
        """Save the current report via an explicit, pre-filled Save-As dialog."""
        if self.qr_view is None or not self.qr_view.subjects_data:
            return
        folder = self.report_model.folder
        default_name = self.report_model.default_csv_name(self.qr_view.shape_token)
        initial = str(Path(folder) / default_name) if folder else default_name
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Quality Report",
            initial,
            "CSV files (*.csv);;All files (*.*)",
        )
        if not path:
            return
        try:
            self.report_model.save_csv(self.qr_view, path)
        except OSError as e:
            QMessageBox.critical(self, "Save Failed", f"Could not write the report:\n\n{e}")
            return
        self.qr_progress_label.setText(f"Saved: {path}")

    # ------------------------------------------------------------------ #
    # Run / cancel (live in region d)
    # ------------------------------------------------------------------ #
    def _run_pipeline(self):
        """Start batch pipeline execution."""
        # Pre-flight validation (first-failure-wins); adapter owns dialog phrasing.
        output_dir = self.output_dir_edit.text()
        form_state = self._form_state()
        subjects = self._run_subjects(form_state)
        ok, kind, invalid_ids = validate_runnable(
            subjects, output_dir, self.roi_shapes, form_state.start_from
        )
        if not ok:
            if kind == "no_subjects" and is_fitted(form_state):
                QMessageBox.critical(
                    self, "Validation Error", "No fitted-maps folder added and no FA map chosen."
                )
            elif kind == "no_subjects":
                QMessageBox.critical(self, "Validation Error", "No subject folders added.")
            elif kind == "invalid_subjects":
                names = ", ".join(invalid_ids[:5])
                if len(invalid_ids) > 5:
                    names += f" (and {len(invalid_ids) - 5} more)"
                QMessageBox.critical(
                    self,
                    "Validation Error",
                    f"Some subjects have missing files:\n{names}\n\n"
                    "Please remove invalid subjects or add missing files.",
                )
            elif kind == "no_roi_shapes":
                QMessageBox.critical(self, "Validation Error", "Add at least one ROI shape.")
            elif kind == "no_output_dir":
                QMessageBox.critical(
                    self, "Validation Error", "Please specify an output directory."
                )
            return

        batch_state = build_batch_state(form_state, subjects)
        if is_fitted(form_state):
            # A row the strip still lists (a warp to reuse that is missing reads
            # to the engine as "no warp, register") stops the run here too.
            fitted = self._fitted_start(form_state)
            unmet = [
                blocker.text
                for blocker in compute_blockers(form_state, subjects, (), fitted)
                if blocker.target == NAV_DATA_INPUT
            ]
            if unmet:
                QMessageBox.critical(self, "Validation Error", "\n".join(unmet))
                return
            # The same refusals the batch route and the CLI make, here so it is a
            # dialog before anything starts rather than a failed worker.
            try:
                check_unique_subject_ids(subjects)
                check_fitted_subjects(batch_state.config, subjects)
            except (SubjectIdCollisionError, FittedMapsError) as e:
                QMessageBox.critical(self, "Validation Error", str(e))
                self._update_run_button_state()
                return
        self.batch_state = batch_state

        # Disable Run, arm Cancel, flip the strip to its running line.
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.setText("Cancel")
        self._update_readiness_strip(None, running=True)

        # Clear log and console tree, then seed the tree with the subjects.
        self.log_text.clear()
        self.console_tree.clear()
        for subject_files in subjects:
            QTreeWidgetItem(self.console_tree, [subject_files.subject_id, "Pending"])

        # No stage-button reset (status coloring dropped, Decision 6).

        self._show_page("console")

        self.result_queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.result_model = ResultModel([s.subject_id for s in subjects])

        # Compose the engine's log sink around the queue: every message still
        # reaches the console, and Log lines are additionally filed. The sink
        # announces the log through the same stream, so the notice lands in the
        # console like any other line.
        self.log_sink = LogFileSink(output_dir, collect_output_config(form_state.output_flags))
        queue_callback = self.log_sink.wrap(self.result_queue.put)
        queue_callback(Log("Starting batch processing..."))

        batch_runner = BatchRunner(self.batch_state)
        self.worker = BatchWorker(
            batch_runner, self.result_queue, self.cancel_event, message_sink=queue_callback
        )
        self.worker.start()

        QTimer.singleShot(100, self._check_results)

    def _cancel_pipeline(self):
        """Signal cancellation at the next subject boundary (Decision 7).

        Sets ``cancel_event``, disables Cancel, and relabels it to "Cancelling…"
        until the worker actually stops (the drain loop sees the thread die and
        the already-emitted ``BatchCancelled`` logs the line). The in-flight
        subject runs to completion; the batch stops before the next subject.
        """
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText("Cancelling…")

    # ------------------------------------------------------------------ #
    # Worker-message drain
    # ------------------------------------------------------------------ #
    def _check_results(self):
        """Poll the result queue for updates (mirrors the Tk ``after`` loop)."""
        try:
            while True:
                msg = self.result_queue.get_nowait()
                self._handle_result(msg)
        except queue.Empty:
            pass

        if self.worker and self.worker.is_alive():
            QTimer.singleShot(100, self._check_results)
        else:
            self._on_run_finished()

    def _handle_result(self, msg):
        """Handle a worker message by applying the model's view-intents."""
        for intent in self.result_model.handle(msg):
            self._apply_intent(intent)

    def _apply_intent(self, intent):
        """Apply a single view-intent from ResultModel to the widgets.

        Every intent's log wording is baked by the model (stage transitions
        included, since PRD 0017); the adapter only pokes widgets.
        """
        if isinstance(intent, AppendLog):
            self._log(intent.text)
        elif isinstance(intent, SetRowStatus):
            self._set_row_status(intent.index, intent.text, intent.tag)
        elif isinstance(intent, ShowBatchResults):
            self._show_batch_results(intent.view)

    def _set_row_status(self, index: int, text: str, tag: str):
        """Set the status cell + colour of the console-tree row at ``index``."""
        if 0 <= index < self.console_tree.topLevelItemCount():
            item = self.console_tree.topLevelItem(index)
            item.setText(1, text)
            color = _ROW_TAG_COLORS.get(tag)
            if color is not None:
                from PySide6.QtGui import QBrush, QColor

                brush = QBrush(QColor(color))
                item.setForeground(0, brush)
                item.setForeground(1, brush)

    def _on_run_finished(self):
        """Tear down after the worker thread dies (region d wires the rest)."""
        self._close_log_file()
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText("Cancel")
        self._update_run_button_state()

    def _clear_layout(self, layout):
        """Recursively remove and delete everything in ``layout``."""
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            else:
                child = item.layout()
                if child is not None:
                    self._clear_layout(child)

    def _show_batch_results(self, view: BatchResultsView):
        """Render the finished batch-results view (built by build_batch_results_table).

        Cells are already formatted strings; the adapter owns only chrome —
        column widths/alignments (``_BATCH_COLUMN_LAYOUT``), the footer buttons,
        and the "Results saved to:" label.
        """
        self._show_page("results")

        self._clear_layout(self.results_page_layout)

        # Title + summary
        title_row = QHBoxLayout()
        title = _bold(QLabel(view.title))
        font = title.font()
        font.setPointSize(font.pointSize() + 2)
        title.setFont(font)
        title_row.addWidget(title)
        title_row.addWidget(QLabel(f"  ({view.summary})"))
        title_row.addStretch()
        self.results_page_layout.addLayout(title_row)

        # Results table — render the columns the builder chose, generically.
        results_group = QGroupBox("Subject Results")
        results_group_layout = QVBoxLayout(results_group)
        tree = QTreeWidget()
        tree.setRootIsDecorated(False)
        tree.setColumnCount(len(view.columns))
        tree.setHeaderLabels([col.label for col in view.columns])
        for i, col in enumerate(view.columns):
            width, _anchor = self._BATCH_COLUMN_LAYOUT.get(col.key, self._BATCH_COLUMN_DEFAULT)
            tree.setColumnWidth(i, width)
        for row in view.rows:
            item = QTreeWidgetItem(tree, [row[col.key] for col in view.columns])
            for i, col in enumerate(view.columns):
                _width, anchor = self._BATCH_COLUMN_LAYOUT.get(col.key, self._BATCH_COLUMN_DEFAULT)
                item.setTextAlignment(i, anchor)
        results_group_layout.addWidget(tree)
        self.batch_results_tree = tree  # Store for export
        self.results_page_layout.addWidget(results_group, stretch=1)

        # Footer: results-on-disk label + folder/viewer buttons. The count comes
        # from the view (built off results_layout.alps_csv_names); the adapter
        # owns only the label wording.
        footer = QHBoxLayout()
        footer.addWidget(
            QLabel(f"Results saved to: {view.output_dir}  ({view.csv_count} CSV files)")
        )
        footer.addStretch()
        open_viewer = QPushButton("View Results")
        open_viewer.clicked.connect(
            lambda _c=False, d=view.output_dir: self._open_results_viewer(d)
        )
        open_folder = QPushButton("Open Output Folder")
        open_folder.clicked.connect(self._open_batch_output_folder)
        footer.addWidget(open_viewer)
        footer.addWidget(open_folder)
        self.results_page_layout.addLayout(footer)

    def _open_batch_output_folder(self):
        """Open the batch output folder in the OS file manager."""
        import subprocess
        import sys

        if self.batch_state and self.batch_state.config.output_dir:
            output_dir = self.batch_state.config.output_dir
            if Path(output_dir).exists():
                if sys.platform == "darwin":
                    subprocess.run(["open", output_dir])
                elif sys.platform == "linux":
                    subprocess.run(["xdg-open", output_dir])
                else:
                    subprocess.run(["explorer", output_dir])

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    def _close_log_file(self):
        """Close the run log, honouring the retention flag (delegated to the sink)."""
        if self.log_sink is not None:
            self.log_sink.close()
            self.log_sink = None

    def _log(self, message: str):
        """Append a timestamped line to the log console.

        The file half of this used to live here; it is the engine's
        :class:`~dti_alps.processing.run_log.LogFileSink` now, composed around
        the worker's message stream, so a headless run leaves the same record.
        The line format is shared with the sink so both agree byte for byte.
        """
        from datetime import datetime

        self.log_text.appendPlainText(format_log_line(message, datetime.now()))
        self.log_text.ensureCursorVisible()


def _subject_id_hint(depth: int, example: str | None) -> str:
    """The line beside the ID-depth spinner: what ``depth`` names, with an example."""
    names = "folder name" if depth == 1 else "folder names"
    if example is None:
        return f"Subject ID: the last {depth} {names} of each run's path"
    return f"Subject ID: last {depth} {names}, e.g. {example}"


def _bold(label: QLabel) -> QLabel:
    """Make a label's font bold in place and return it (for inline use)."""
    font = label.font()
    font.setBold(True)
    label.setFont(font)
    return label


def _column_heading(text: str) -> QLabel:
    """A table column's heading: muted, so it reads as a caption, not a value."""
    label = QLabel(text)
    label.setStyleSheet("color: gray;")
    return label


def _hline() -> QWidget:
    """A horizontal separator line."""
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line


def launch_app(output_folder: str | None = None):
    """Launch the DTI-ALPS main application as a standalone app.

    Mirrors :func:`dti_alps.gui.viewer.launch_viewer`: reuses an existing
    ``QApplication`` if one is running, otherwise owns one and runs its event
    loop. ``output_folder`` is accepted for signature symmetry with the viewer
    and is currently unused by the main window.
    """
    import sys

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QApplication(sys.argv)

    window = DTIALPSApplication()
    window.show()

    if owns_app:
        app.exec()
    return window


if __name__ == "__main__":
    launch_app()
