"""
The ``run`` verb: execute the full pipeline headlessly.

Everything the GUI can start, from a terminal, over a whole cohort::

    dti-alps run --subjects /data/cohort --output /data/out

Configuration is **hybrid**. The knobs that vary per invocation -- where the data
is, where output goes, ROI shapes, ALPS method, acquisition parameters -- are
flags. The deep, rarely-touched surface (61 per-stage tool options across eight
stages, plus 15 output-retention booleans) lives in an optional **protocol
file**, which the GUI exports. A flat argparse mirror of ~95 knobs would be
unusable to type and a permanent maintenance liability; a protocol file plus
``--opt`` covers the same ground with no per-option maintenance.

**Precedence is defaults < protocol file < flags.** Every flag that also exists
in the protocol carries ``default=None`` in argparse and is applied only when
not ``None``. This is load-bearing: a flag defaulting to, say, ``FA_THRESHOLD``
would silently clobber a protocol that set ``0.35``, and it would look for all
the world like the file had been ignored.
"""

import argparse
import os
import signal
import sys
from collections.abc import Mapping
from dataclasses import fields
from typing import TYPE_CHECKING, NamedTuple

from ..processing.constants import (
    ALPS_METHODS,
    FA_THRESHOLD,
    ROI_METHOD_OPTIONS,
    START_FROM_FITTED,
    START_FROM_RAW,
    TENSOR_COMPONENTS,
    TENSOR_ORDER_FSL,
    TENSOR_ORDER_MRTRIX,
    TENSOR_ORDERS,
    AdaptiveSearchConfig,
)
from ..processing.fitted_maps import DEFAULT_PATTERNS
from ..processing.fitted_maps import ROLES as FITTED_ROLES
from ..processing.state import BatchConfig
from .validators import (
    SEARCH_MAX,
    SEARCH_MIN,
    SPHERE_RADIUS_MAX,
    SPHERE_RADIUS_MIN,
    SQUARE_LENGTH_MAX,
    SQUARE_LENGTH_MIN,
    validate_search_value,
    validate_sphere_radii,
    validate_square_lengths,
)

if TYPE_CHECKING:
    from ..processing.fitted_maps import FittedDiscovery

# --- The --opt stage vocabulary ---------------------------------------------
# Derived from BatchConfig's own `*_options` field names -- `dwifslpreproc_options`
# -> `dwifslpreproc`, `synb0_eddy_options` -> `synb0_eddy`. Deriving rather than
# transcribing means the vocabulary cannot drift as stages are added, and it is
# why the CLI does not need to import the GUI's option catalogs (which would make
# the second front end a client of the first).
_OPTIONS_SUFFIX = "_options"


def option_stages() -> dict[str, str]:
    """Map each ``--opt`` stage name to the ``BatchConfig`` field it fills."""
    return {
        f.name[: -len(_OPTIONS_SUFFIX)]: f.name
        for f in fields(BatchConfig)
        if f.name.endswith(_OPTIONS_SUFFIX)
    }


# The stages whose tool accepts ``-nthreads``: the MRtrix3 commands. FLIRT and
# FNIRT are FSL and take no such flag, and the synB0 eddy options are passed to
# `eddy`, which spells its thread control differently. A per-stage `--opt` beats
# this fan-out, so an unusual case is still expressible.
NTHREADS_STAGES = ("dwidenoise", "mrdegibbs", "dwifslpreproc", "dwi2tensor", "tensor2metric")
NTHREADS_FLAG = "-nthreads"

# Flags for staging and for the stages an ROI-only run never reaches, each with
# its argparse dest. Refused alongside --fitted rather than ignored: a flag that
# is accepted and does nothing reads as a flag that was applied. Every one of
# them is `None` or `False` when absent, which is what the check tests.
FLAGS_INERT_WITH_FITTED = (
    ("--pe-dir", "pe_dir"),
    ("--readout", "readout"),
    ("--rpe-scheme", "rpe_scheme"),
    ("--rpe", "rpe"),
    ("--synb0-dir", "synb0_dir"),
    ("--no-denoise", "no_denoise"),
    ("--no-degibbs", "no_degibbs"),
    ("--staging", "staging"),
    ("--staging-dir", "staging_dir"),
    ("--json", "json"),
    ("--nthreads", "nthreads"),
)

# The `--opt` stages an ROI-only run can reach: registration's two tools. An
# option for any other stage is refused alongside --fitted. Listing the stages
# that run, not the ones that do not, means a stage added later is refused until
# someone decides it belongs here -- loud, where the reverse would be silent.
OPT_STAGES_WITH_FITTED = ("flirt", "fnirt")

EPILOG = """
Examples:
  %(prog)s --subjects /data/cohort --output /data/out
      The simplest complete run: discovery, defaults, one command.

  %(prog)s --subjects /bids/sub-*/ses-1/dwi --output /data/out \\
      --config study-protocol.json --id-depth 3 --sphere 2,3 --nthreads 8
      A BIDS cohort (expanded by the shell), a protocol exported from the GUI,
      ids deep enough to stay distinct, and tuned ROIs.

  %(prog)s --subjects /bids/sub-*/ses-1/dwi --output /data/out --dry-run
      Resolve the subject list and report preflight without processing --
      ten seconds instead of a wasted weekend on a mis-typed glob.

  %(prog)s --subjects /data/cohort --output /data/out --resume
      Skip subjects already completed under this exact protocol.

  %(prog)s --fitted /data/fitted/sub-01 --output /data/out
      An ROI-only run: start from one subject's fitted maps (FA, tensor, V1)
      and run only ROI placement and ALPS calculation. Registration runs first
      unless the folder already holds a registration/ warp.

  %(prog)s --fitted /data/fitted/sub-01 --output /data/out --dry-run
      Check the folder and list the stages the ROI-only run would execute.

  %(prog)s --fitted /data/fitted/sub-01 --output /data/out \\
      --fitted-pattern FA='*_fractional.nii.gz' --fitted-file warp=/data/reg/sub-01_warp.nii.gz
      An ROI-only run over maps named or kept another way: search the folder
      for the FA map under another name, and read the warp from elsewhere.

  %(prog)s --fitted /data/fsl/sub-01 --output /data/out --tensor-order fsl \\
      --fitted-pattern tensor='dti_tensor.nii.gz'
      An ROI-only run over FSL dtifit output: the tensor is in FSL component
      order, and is rewritten into MRtrix order as it is imported.

Exit codes:
  0  every subject completed        2  usage or configuration error
  1  finished with >=1 failure      3  preflight failure (missing tool)
                                  130  interrupted (Ctrl-C)
"""


def equivalent_command(
    subject_paths: list[str],
    output_dir: str,
    config_path: str = "",
    id_depth: int = 1,
    fitted_dir: str | None = None,
    fitted_patterns: Mapping[str, str] | None = None,
    fitted_files: Mapping[str, str] | None = None,
) -> str:
    """
    The ``dti-alps run`` command line equivalent to a given set of paths.

    Rendered here rather than in the GUI so the flag spellings have one home: a
    hand-written twin in the Qt adapter would drift the first time a flag was
    renamed, and it would drift silently -- the string looks fine either way.
    (A test asserts the rendered command parses back through the real grammar,
    which is what actually makes drift impossible.)

    This is the bridge the whole feature exists for: configure interactively
    once, copy the line, scale on the cluster. Without it, a researcher who
    exports a protocol still has to go and read ``run --help`` to learn how to
    consume it.

    ``fitted_dir`` is None for a run from raw DWI. Anything else is an ROI-only
    run: the command names that fitted-maps folder (a placeholder while it is
    empty) and ``subject_paths`` is not read. Only such a run reads
    ``fitted_patterns`` (role -> name pattern; one that is the role's default
    is not emitted) and ``fitted_files`` (role -> a file picked by hand). Both
    follow the folder, patterns first, each in the engine's role order.

    >>> equivalent_command(["/data/cohort"], "/data/out")
    'dti-alps run --subjects /data/cohort --output /data/out'
    >>> equivalent_command([], "/data/out", fitted_dir="/data/fitted/sub-01")
    'dti-alps run --fitted /data/fitted/sub-01 --output /data/out'
    """
    parts = ["dti-alps", "run"]
    if fitted_dir is not None:
        parts += ["--fitted", _quote(fitted_dir) if fitted_dir else "<FITTED_MAPS_FOLDER>"]
        patterns, files = fitted_patterns or {}, fitted_files or {}
        for role in FITTED_ROLES:
            if patterns.get(role, DEFAULT_PATTERNS[role]) != DEFAULT_PATTERNS[role]:
                parts += ["--fitted-pattern", f"{role}={_quote(patterns[role])}"]
        for role in FITTED_ROLES:
            if files.get(role):
                parts += ["--fitted-file", f"{role}={_quote(files[role])}"]
    else:
        for path in subject_paths:
            parts += ["--subjects", _quote(path)]
        if not subject_paths:
            parts += ["--subjects", "<SUBJECT_FOLDER>"]
    parts += ["--output", _quote(output_dir) if output_dir else "<OUTPUT_DIR>"]
    if id_depth != 1:
        parts += ["--id-depth", str(id_depth)]
    if config_path:
        parts += ["--config", _quote(config_path)]
    return " ".join(parts)


def _quote(path: str) -> str:
    """
    Shell-quote a path only when it needs it, so the common case stays readable.

    Placeholders are rendered unquoted by their callers -- ``'<OUTPUT_DIR>'`` in
    quotes reads as a literal path somebody forgot to fill in, which is the
    opposite of the hint it is meant to be.
    """
    import shlex

    return shlex.quote(path)


def _validate_opt(value: str) -> tuple[str, str, str]:
    """Parse and validate one ``--opt STAGE:NAME=VALUE``."""
    stages = option_stages()

    if ":" not in value or "=" not in value.split(":", 1)[1]:
        raise argparse.ArgumentTypeError(
            f"expected STAGE:NAME=VALUE, got '{value}' (e.g. dwifslpreproc:-eddy_options='--repol')"
        )

    stage, rest = value.split(":", 1)
    name, raw = rest.split("=", 1)

    if stage not in stages:
        raise argparse.ArgumentTypeError(
            f"unknown stage '{stage}'. Valid stages: {', '.join(sorted(stages))}"
        )
    if not name:
        raise argparse.ArgumentTypeError(f"missing option name in '{value}'")

    return (stage, name, raw)


def _coerce(raw: str):
    """
    Turn a ``--opt`` value into what ``commands.py`` expects.

    An empty value is a flag (``True``), because ``--opt dwi2tensor:-ols=`` is
    how a no-argument option is spelled on a command line. Numbers are coerced
    so they reach the option dict the way the GUI's ``int`` widgets deliver
    them; everything else stays a string.
    """
    if raw == "":
        return True
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            continue
    return raw


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Wire the ``run`` flags onto ``parser``, in five groups."""
    data = parser.add_argument_group("data")
    data.add_argument(
        "--subjects",
        action="append",
        metavar="PATH",
        default=None,
        help=(
            "Folder to discover subjects in; repeatable. Each path is scanned "
            "exactly as the GUI's 'Add folder' does (one level of subdirectory "
            "fallback). Deeper trees are reached with a shell glob, e.g. "
            "--subjects /bids/sub-*/ses-1/dwi"
        ),
    )
    data.add_argument(
        "--dwi",
        metavar="FILE",
        help="Single-subject escape hatch: the diffusion image (requires --bvec/--bval)",
    )
    data.add_argument("--bvec", metavar="FILE", help="Gradient directions for --dwi")
    data.add_argument("--bval", metavar="FILE", help="b-values for --dwi")
    data.add_argument("--json", metavar="FILE", help="BIDS JSON sidecar for --dwi")
    data.add_argument(
        "--rpe",
        metavar="FILE",
        help=(
            "Reverse phase-encoding image for --dwi. The only way to override "
            "discovery's first-match guess (inert unless --rpe-scheme pair)"
        ),
    )
    data.add_argument(
        "--fitted",
        metavar="DIR",
        default=None,
        help=(
            "ROI-only run: one subject's fitted-maps folder, holding *_FA, "
            "*_tensor and *_V1 (.nii.gz), plus *_L2, *_L3, *_V2, *_V3 for "
            "ALPS-PAS, and either a registration/ subfolder with the "
            "*_jhu2subject_warp_coef inverse warp, which is reused, or "
            "*_dwi_preproc.nii.gz with *_bvecs_preproc and *_bvals_preproc, from "
            "which registration runs. The tensor is read in MRtrix component "
            f"order ({', '.join(TENSOR_COMPONENTS[TENSOR_ORDER_MRTRIX])}) unless "
            "--tensor-order says otherwise. Preprocessing and DTI fitting never run, so "
            f"{', '.join(flag for flag, _ in FLAGS_INERT_WITH_FITTED)} and any "
            f"--opt outside {'/'.join(OPT_STAGES_WITH_FITTED)} are usage errors "
            "alongside it; the folder is never written to"
        ),
    )
    data.add_argument(
        "--fitted-pattern",
        action="append",
        metavar="ROLE=GLOB",
        help=(
            "With --fitted: the name pattern DIR is searched with for one role, in "
            "place of the default; a glob relative to DIR, which may contain / "
            "(repeatable, once per role). ROLE is one of "
            f"{', '.join(FITTED_ROLES)}. Quote the glob so the shell leaves it alone"
        ),
    )
    data.add_argument(
        "--fitted-file",
        action="append",
        metavar="ROLE=PATH",
        help=(
            "With --fitted: the file to read for one role, wherever it is; it wins "
            "over whatever DIR holds for that role (repeatable, once per role). "
            "--fitted-file warp=PATH makes the run reuse that warp. The file is "
            "only read"
        ),
    )
    data.add_argument(
        "--tensor-order",
        choices=TENSOR_ORDERS,
        default=None,
        help=(
            "With --fitted: the component order the tensor was written in, overriding "
            "the protocol's (default: mrtrix). mrtrix is dwi2tensor's order ("
            f"{', '.join(TENSOR_COMPONENTS[TENSOR_ORDER_MRTRIX])}); fsl is dtifit's ("
            f"{', '.join(TENSOR_COMPONENTS[TENSOR_ORDER_FSL])}), which is rewritten "
            "into MRtrix order as it is imported. A tensor whose order is declared "
            "wrongly fails its subject before ROI placement"
        ),
    )
    data.add_argument(
        "--id-depth",
        type=int,
        default=1,
        metavar="N",
        help=(
            "How many trailing path components form each subject id (default: 1, "
            "the folder name). --id-depth 3 turns sub-01/ses-1/dwi into "
            "sub-01_ses-1_dwi, which a BIDS cohort needs to stay distinguishable"
        ),
    )

    placement = parser.add_argument_group("placement")
    placement.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="Where results land. Required -- a protocol file carries no paths",
    )
    placement.add_argument(
        "--staging",
        action="store_true",
        help="Stage data to fast local storage first (for slow network mounts)",
    )
    placement.add_argument(
        "--staging-dir", metavar="DIR", help="Staging base directory (default: system temp)"
    )

    protocol = parser.add_argument_group("protocol source")
    protocol.add_argument(
        "--config",
        metavar="FILE",
        help="Protocol file (JSON) exported from the GUI. Flags below override it",
    )

    acq = parser.add_argument_group("acquisition")
    acq.add_argument(
        "--pe-dir",
        choices=["AP", "PA", "LR", "RL", "SI", "IS"],
        default=None,
        help=(
            "Phase-encoding direction. Setting it explicitly also disables "
            "JSON-sidecar auto-detection, which would otherwise overrule it"
        ),
    )
    acq.add_argument(
        "--readout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Total readout time. Omitted: auto-extract from the JSON sidecar/NIfTI",
    )
    acq.add_argument(
        "--rpe-scheme",
        choices=["none", "pair", "all", "header"],
        default=None,
        help="Reverse phase-encoding scheme passed to dwifslpreproc",
    )
    acq.add_argument(
        "--synb0-dir",
        metavar="DIR",
        default=None,
        help=(
            "synB0-DISCO OUTPUTS directory. Supplying it selects the 10-stage "
            "route (eddy with synB0's topup outputs) instead of dwifslpreproc"
        ),
    )

    stages = parser.add_argument_group("stages")
    stages.add_argument("--no-denoise", action="store_true", help="Skip dwidenoise")
    stages.add_argument("--no-degibbs", action="store_true", help="Skip mrdegibbs")

    roi = parser.add_argument_group("ROI / ALPS")
    roi.add_argument(
        "--sphere",
        type=validate_sphere_radii,
        metavar="RADIUS[,RADIUS,...]",
        help=(
            f"Spherical ROIs of the given radius/radii "
            f"({SPHERE_RADIUS_MIN}-{SPHERE_RADIUS_MAX} mm), comma-separated"
        ),
    )
    roi.add_argument(
        "--square",
        type=validate_square_lengths,
        metavar="LENGTH[,LENGTH,...]",
        help=(
            f"Single-slice square ROIs of the given side length(s) "
            f"({SQUARE_LENGTH_MIN}-{SQUARE_LENGTH_MAX} mm), comma-separated"
        ),
    )
    roi.add_argument(
        "--roi-method",
        choices=ROI_METHOD_OPTIONS,
        default=None,
        help="ROI placement method (reanalyze takes the same flag)",
    )
    search_suffix = f"(±voxels, {SEARCH_MIN}-{SEARCH_MAX}; inert unless Adaptive placement runs)"
    for flag, dest_help in (
        ("--search-x", "Adaptive search window in X"),
        ("--search-y", "Adaptive search window in Y"),
        ("--search-z", "Adaptive search window in Z"),
        ("--max-pair-y-offset", "Max Y offset between the projection and association ROIs"),
        ("--max-pair-z-offset", "Max Z offset between the projection and association ROIs"),
    ):
        roi.add_argument(
            flag,
            type=validate_search_value,
            default=None,
            metavar="N",
            help=f"{dest_help} {search_suffix}",
        )
    roi.add_argument(
        "--method",
        choices=ALPS_METHODS,
        default=None,
        help="ALPS calculation method",
    )
    roi.add_argument(
        "--fa-threshold",
        type=float,
        default=None,
        metavar="F",
        help=f"FA threshold for filtering CSF voxels (default: {FA_THRESHOLD})",
    )

    tooling = parser.add_argument_group("tooling")
    tooling.add_argument(
        "--opt",
        action="append",
        type=_validate_opt,
        default=None,
        metavar="STAGE:NAME=VALUE",
        help=(
            "Set any tool option, repeatable, e.g. "
            "--opt dwifslpreproc:-eddy_options='--repol --slm=linear'. "
            f"Stages: {', '.join(sorted(option_stages()))}"
        ),
    )
    tooling.add_argument(
        "--nthreads",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Thread count for every MRtrix3 stage at once (wire it to "
            "$SLURM_CPUS_PER_TASK). A per-stage --opt wins over it"
        ),
    )

    execution = parser.add_argument_group("execution")
    execution.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve subjects, report preflight, print what would happen, and exit",
    )
    execution.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip subjects already completed under this exact protocol. An edited "
            "protocol reprocesses everything, so a cohort is never half-and-half"
        ),
    )
    execution.add_argument(
        "--fail-fast", action="store_true", help="Stop at the first subject failure"
    )
    execution.add_argument("--quiet", action="store_true", help="Suppress raw MRtrix3/FSL output")


# ---------------------------------------------------------------------------
# Config assembly
# ---------------------------------------------------------------------------


def build_config(args: argparse.Namespace) -> BatchConfig:
    """
    Assemble the ``BatchConfig`` for this invocation.

    Defaults < protocol file < flags. Placement comes from flags only -- the
    protocol carries none -- which is what removes the "does an absent --output
    mean use the file's path?" ambiguity.

    Raises
    ------
    ProtocolError
        The ``--config`` file is unreadable or carries unknown keys.
    """
    from ..processing.config_io import read_protocol

    config = BatchConfig()
    if args.config:
        config = read_protocol(args.config)

    # Placement: flags only.
    config.output_dir = os.path.abspath(args.output)
    if args.fitted:
        # Supplying the folder selects the start point, as --synb0-dir selects
        # its route. The reverse does not hold: see `execute`. The fitted
        # inputs the folder holds go onto the subject, not the configuration:
        # `resolve_fitted_inputs` finds them once the ALPS method that decides
        # them is known.
        config.start_from = START_FROM_FITTED
        # Protocol, so not placement: but what the data is, and the flag wins
        # over the file as every protocol flag does.
        if args.tensor_order:
            config.tensor_order = args.tensor_order
    config.staging_enabled = args.staging
    config.staging_dir = args.staging_dir

    _apply_acquisition(config, args)
    _apply_stages(config, args)
    _apply_roi(config, args)
    _apply_tooling(config, args)

    return config


def _apply_acquisition(config: BatchConfig, args: argparse.Namespace) -> None:
    if args.pe_dir is not None:
        config.pe_direction = args.pe_dir
        # `auto_pe_direction` defaults True and BatchRunner lets a JSON sidecar
        # override `pe_direction`, so without this an explicit --pe-dir AP would
        # do nothing for any subject carrying a sidecar that says `j`. Making the
        # explicit flag disable auto-detection is the least surprising reading,
        # and it avoids a separate --no-auto-pe nobody would think to reach for.
        config.auto_pe_direction = False
    if args.readout is not None:
        config.readout_time = args.readout
    if args.rpe_scheme is not None:
        config.rpe_scheme = args.rpe_scheme
    if args.synb0_dir is not None:
        # Supplying the input selects the route; a redundant --use-synb0 mode
        # flag would only create a state where one is set and the other is not.
        config.synb0_output_dir = args.synb0_dir
        config.use_synb0 = True


def _apply_stages(config: BatchConfig, args: argparse.Namespace) -> None:
    # These are `store_true`, so "absent" is False, and False must mean "say
    # nothing" rather than "run the stage" -- otherwise omitting --no-denoise
    # would re-enable a stage the protocol had switched off.
    if args.no_denoise:
        config.run_denoising = False
    if args.no_degibbs:
        config.run_degibbs = False


def _apply_roi(config: BatchConfig, args: argparse.Namespace) -> None:
    shapes: list[dict] = []
    if args.sphere:
        shapes.extend({"type": "sphere", "radius": r} for r in args.sphere)
    if args.square:
        shapes.extend({"type": "square", "length": length} for length in args.square)
    if shapes:
        config.roi_shapes = shapes

    if args.roi_method is not None:
        config.adaptive_roi_placement = args.roi_method
    if args.method is not None:
        config.alps_method = args.method
    if args.fa_threshold is not None:
        config.fa_threshold = args.fa_threshold

    # The envelope is a frozen value, so a partial override rebuilds it from the
    # current one -- setting only --search-x must not reset the other four.
    current = config.adaptive_search
    overrides = {
        "search_x": args.search_x,
        "search_y": args.search_y,
        "search_z": args.search_z,
        "max_pair_y_offset": args.max_pair_y_offset,
        "max_pair_z_offset": args.max_pair_z_offset,
    }
    if any(v is not None for v in overrides.values()):
        config.adaptive_search = AdaptiveSearchConfig(
            **{
                name: (value if value is not None else getattr(current, name))
                for name, value in overrides.items()
            }
        )


def _apply_tooling(config: BatchConfig, args: argparse.Namespace) -> None:
    stages = option_stages()

    # --nthreads first, so an explicit per-stage --opt overrides it.
    if args.nthreads is not None:
        for stage in NTHREADS_STAGES:
            getattr(config, stages[stage])[NTHREADS_FLAG] = args.nthreads

    for stage, name, raw in args.opt or []:
        getattr(config, stages[stage])[name] = _coerce(raw)


# ---------------------------------------------------------------------------
# Subject resolution
# ---------------------------------------------------------------------------


def resolve_subjects(
    args: argparse.Namespace, fitted_inputs: Mapping[str, str] | None = None
) -> list:
    """
    Turn the data flags into a deduped subject list.

    ``--subjects`` goes through ``discover_with_subdir_fallback`` -- identical
    semantics to the GUI's "Add folder" -- and repeats are deduped by DWI path.
    BIDS trees are handled by the shell rather than by new discovery code: shell
    globbing is more expressive than any ``--depth`` flag, and a recursive walk
    here would be CLI-only behaviour, so GUI and CLI discovery would diverge.
    """
    from ..processing.discovery import (
        SubjectFiles,
        discover_with_subdir_fallback,
        new_unique_runs,
        subject_id_from_path,
    )

    if args.fitted:
        # An ROI-only subject carries its own fitted inputs and is named by the
        # directory its FA map is in. With no FA map there is no run either;
        # the folder names the refusal.
        fa_path = (fitted_inputs or {}).get("FA")
        folder = os.path.dirname(fa_path) if fa_path else os.path.abspath(args.fitted)
        return [
            SubjectFiles(
                folder_path=folder,
                subject_id=subject_id_from_path(folder, args.id_depth),
                fitted_inputs=dict(fitted_inputs or {}),
            )
        ]

    if args.dwi:
        folder = os.path.dirname(os.path.abspath(args.dwi))
        return [
            SubjectFiles(
                folder_path=folder,
                subject_id=subject_id_from_path(folder, args.id_depth),
                dwi_path=args.dwi,
                bvec_path=args.bvec,
                bval_path=args.bval,
                json_sidecar_path=args.json,
                reverse_pe_path=args.rpe,
            )
        ]

    subjects: list = []
    for path in args.subjects or []:
        discovered = discover_with_subdir_fallback(path, args.id_depth)
        subjects.extend(new_unique_runs(subjects, discovered))
    return subjects


class FittedOverrides(NamedTuple):
    """What ``--fitted-pattern`` and ``--fitted-file`` change about the ``--fitted`` folder."""

    patterns: dict[str, str]  # role -> name pattern replacing the default
    files: dict[str, str]  # role -> absolute path, winning over discovery


def _role_values(flag: str, values: list[str] | None) -> dict[str, str]:
    """
    Parse one repeatable ``ROLE=VALUE`` flag into role -> value.

    Split at the first ``=``, so a value may hold one. Raises ``ValueError``,
    worded for the user, on a value that is not ``ROLE=VALUE``, a role that is
    not one of the engine's, or a role given more than once.
    """
    parsed: dict[str, str] = {}
    for given in values or []:
        role, equals, value = given.partition("=")
        if not (equals and role and value):
            raise ValueError(f"{flag} takes ROLE=VALUE, both non-empty; got {given!r}")
        if role not in FITTED_ROLES:
            raise ValueError(
                f"{flag}: unknown role {role!r}. The roles are {', '.join(FITTED_ROLES)}"
            )
        if role in parsed:
            raise ValueError(f"{flag} gives the role {role} more than once")
        parsed[role] = value
    return parsed


def fitted_overrides(args: argparse.Namespace) -> FittedOverrides:
    """
    The name patterns and explicit files given alongside ``--fitted``.

    Explicit paths are made absolute. Raises ``ValueError`` with the usage
    error when either flag is malformed; ``validate_data_flags`` reports it.
    """
    files = _role_values("--fitted-file", args.fitted_file)
    return FittedOverrides(
        patterns=_role_values("--fitted-pattern", args.fitted_pattern),
        files={role: os.path.abspath(path) for role, path in files.items()},
    )


class ResolvedFittedInputs(NamedTuple):
    """One subject's fitted inputs as the flags give them, and where each came from."""

    # The ``--fitted`` folder's discovery with each ``--fitted-file`` laid over
    # it: its ``paths`` are the mapping the subject carries, and it says what
    # is still missing or ambiguous and so has no path there.
    discovery: "FittedDiscovery"
    # The roles whose path is a ``--fitted-file``; every other came from discovery.
    explicit: frozenset[str]


def resolve_fitted_inputs(args: argparse.Namespace, config: BatchConfig) -> ResolvedFittedInputs:
    """
    Find the subject's fitted inputs: the ``--fitted`` folder, as modified.

    The folder is searched with the default name patterns overlaid by the
    ``--fitted-pattern`` ones. Each ``--fitted-file`` then replaces whatever
    the search reported for its role -- found, missing or ambiguous -- the way
    a row picked by hand wins in the GUI. A file given for a role the ALPS
    method does not read is dropped, as discovery never looks for one.

    Reads names only: a ``--fitted-file`` that does not exist is refused by
    ``check_fitted_run``, like any other unreadable input.
    """
    from dataclasses import replace

    from ..processing.fitted_maps import FOUND, discover_fitted_inputs

    overrides = fitted_overrides(args)
    found = discover_fitted_inputs(
        os.path.abspath(args.fitted), config.alps_method, overrides.patterns
    )
    files = tuple(
        replace(item, status=FOUND, path=overrides.files[item.role], matches=())
        if item.role in overrides.files
        else item
        for item in found.files
    )
    return ResolvedFittedInputs(
        discovery=replace(found, files=files),
        explicit=frozenset(item.role for item in files if item.role in overrides.files),
    )


def validate_data_flags(args: argparse.Namespace) -> str | None:
    """Return a usage error for the data flags, or ``None`` if they are coherent."""
    single = [args.dwi, args.bvec, args.bval]

    if args.fitted and (args.subjects or any(single)):
        return "--fitted and --subjects/--dwi/--bvec/--bval are mutually exclusive"
    if args.subjects and any(single):
        return "--subjects and --dwi/--bvec/--bval are mutually exclusive"
    if not args.fitted:
        modifiers = [
            flag
            for flag, values in (
                ("--fitted-pattern", args.fitted_pattern),
                ("--fitted-file", args.fitted_file),
                ("--tensor-order", args.tensor_order),
            )
            if values
        ]
        if modifiers:
            return f"{' and '.join(modifiers)} cannot be used without --fitted DIR"
    else:
        try:
            fitted_overrides(args)
        except ValueError as err:
            return str(err)
        given = ((flag, getattr(args, dest)) for flag, dest in FLAGS_INERT_WITH_FITTED)
        # Not truthiness: `--readout 0` is a flag that was passed.
        inert = [flag for flag, value in given if value is not None and value is not False]
        inert += [
            f"--opt {stage}:{name}"
            for stage, name, _ in args.opt or []
            if stage not in OPT_STAGES_WITH_FITTED
        ]
        if inert:
            return (
                f"{', '.join(inert)} cannot be combined with --fitted: an ROI-only run "
                "never stages data, preprocesses or fits, so "
                f"{'it' if len(inert) == 1 else 'they'} would have no effect"
            )
        return None if args.id_depth >= 1 else f"--id-depth must be at least 1, got {args.id_depth}"
    if not args.subjects and not any(single):
        return "one of --subjects, --dwi/--bvec/--bval or --fitted is required"
    if any(single) and not all(single):
        return "--dwi, --bvec and --bval must be given together"
    if args.id_depth < 1:
        return f"--id-depth must be at least 1, got {args.id_depth}"
    return None


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


def preflight(use_synb0: bool, start_from: str, reuses_warp: bool) -> list[str]:
    """
    Return the external commands that are missing, in report order.

    What is required follows the start point: an ROI-only run needs no
    preprocessing or fitting tool, and ``dwi2mask`` only when it has no warp to
    reuse.

    A thin re-export of the engine's :func:`~dti_alps.processing.commands.preflight`
    so the GUI asks the same question (it cannot import a CLI module). Kept as a
    module-level name because the suite monkeypatches ``run.preflight`` to fake a
    broken PATH.
    """
    from ..processing.commands import preflight as engine_preflight

    return engine_preflight(use_synb0, start_from, reuses_warp)


def _preflight_report(missing: list[str]) -> list[str]:
    if not missing:
        return ["Preflight: all required MRtrix3 and FSL commands found."]
    return [
        "Preflight FAILED. These commands are not on PATH:",
        *(f"  {cmd}" for cmd in missing),
        "",
        "Install MRtrix3 and FSL, or load the modules that provide them, and retry.",
    ]


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def partition_for_resume(subjects: list, config: BatchConfig) -> tuple[list, list]:
    """
    Split ``subjects`` into (already done under this protocol, still to do).

    The completion marker's protocol hash is what makes this safe rather than
    heuristic -- see ``results_layout.CompletionMarker``.
    """
    from ..processing.config_io import protocol_hash
    from ..processing.results_layout import is_complete_for_protocol

    digest = protocol_hash(config)
    done, todo = [], []
    for subject in subjects:
        subject_dir = os.path.join(config.output_dir, subject.subject_id)
        (done if is_complete_for_protocol(subject_dir, digest) else todo).append(subject)
    return done, todo


def _results_from_markers(subjects: list, config: BatchConfig) -> list:
    """
    Rebuild ``SubjectResult`` rows for resumed subjects from their markers.

    Without this the results CSV of a resumed run would hold only the subjects
    processed in *this* invocation -- so resuming at 180 of 200 would produce a
    20-row cohort file, which is a worse outcome than the recomputation resume
    exists to avoid.
    """
    from ..processing.results_layout import read_completion_marker
    from ..processing.state import SubjectResult

    rows = []
    for subject in subjects:
        marker = read_completion_marker(os.path.join(config.output_dir, subject.subject_id))
        result = SubjectResult(
            subject_id=subject.subject_id,
            folder_path=subject.folder_path,
            status="completed",
            alps_results_by_shape=dict(marker.alps_by_shape) if marker else {},
        )
        # The primary fields feed the single-CSV fallback path; take the first
        # shape, matching how BatchRunner populates them from a live run.
        for shape in result.alps_results_by_shape.values():
            result.alps_method = shape.get("alps_method")
            result.alps_lab_left = shape.get("alps_lab_left")
            result.alps_lab_right = shape.get("alps_lab_right")
            result.alps_lab_bilateral = shape.get("alps_lab_bilateral")
            result.alps_pas_left = shape.get("alps_pas_left")
            result.alps_pas_right = shape.get("alps_pas_right")
            result.alps_pas_bilateral = shape.get("alps_pas_bilateral")
            break
        rows.append(result)
    return rows


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------


def execute(args: argparse.Namespace) -> int:
    """Run the pipeline over the resolved cohort. Returns the process exit code."""
    from ..processing.batch import BatchRunner
    from ..processing.config_io import ProtocolError
    from ..processing.discovery import (
        MissingReversePeError,
        SubjectIdCollisionError,
        check_reverse_pe_available,
        check_unique_subject_ids,
    )
    from ..processing.fitted_maps import FittedMapsError, check_fitted_run
    from ..processing.run_log import LogFileSink
    from ..processing.state import BatchState
    from . import render
    from .main import EXIT_FAILURES, EXIT_INTERRUPTED, EXIT_OK, EXIT_PREFLIGHT, EXIT_USAGE

    def fail(message: str) -> int:
        print(f"ERROR: {message}", file=sys.stderr)
        return EXIT_USAGE

    usage_error = validate_data_flags(args)
    if usage_error:
        return fail(usage_error)

    try:
        config = build_config(args)
    except ProtocolError as err:
        return fail(str(err))

    from_fitted = config.start_from == START_FROM_FITTED
    if from_fitted and not args.fitted:
        # The fitted inputs are run placement, so an ROI-only protocol cannot carry them.
        return fail(
            f"{args.config} describes an ROI-only run (start_from: {START_FROM_FITTED}). "
            f"Pass --fitted DIR, or set start_from to {START_FROM_RAW}"
        )

    resolved = resolve_fitted_inputs(args, config) if from_fitted else None
    discovery = resolved.discovery if resolved else None
    subjects = resolve_subjects(args, discovery.paths if discovery else None)
    if not subjects:
        return fail("no subjects found. Check the paths given to --subjects")

    try:
        check_unique_subject_ids(subjects)
    except SubjectIdCollisionError as err:
        return fail(str(err))

    inspection = None
    try:
        if from_fitted:
            inspection = check_fitted_run(config, subjects[0], discovery)
        else:
            check_reverse_pe_available(subjects, config.rpe_scheme, config.use_synb0)
    except (MissingReversePeError, FittedMapsError) as err:
        return fail(str(err))

    reuses_warp = inspection is not None and inspection.reuses_warp
    missing = preflight(config.use_synb0, config.start_from, reuses_warp)

    if args.dry_run:
        if resolved is not None:
            table = render.format_fitted_table(
                subjects[0].subject_id,
                resolved.discovery,
                config.output_dir,
                resolved.explicit,
                config.tensor_order,
            )
        else:
            table = render.format_subject_table(subjects, config.output_dir, args.id_depth)
        for line in table:
            print(line)
        if args.resume:
            done, todo = partition_for_resume(subjects, config)
            print(f"--resume: {len(done)} already complete, {len(todo)} to process")
        for line in _preflight_report(missing):
            print(line)
        return EXIT_PREFLIGHT if missing else EXIT_OK

    if missing:
        for line in _preflight_report(missing):
            print(line, file=sys.stderr)
        return EXIT_PREFLIGHT

    # An ROI-only subject has no DWI; its inputs were inspected above.
    invalid = [] if from_fitted else [s.subject_id for s in subjects if not s.is_valid]
    if invalid:
        return fail("these subjects are missing required files: " + ", ".join(invalid[:10]))

    resumed: list = []
    if args.resume:
        resumed, subjects = partition_for_resume(subjects, config)
        if resumed:
            print(f"Resuming: skipping {len(resumed)} subject(s) already complete")
        if not subjects:
            print("Nothing to do -- every subject is already complete.")
            return EXIT_OK

    batch_state = BatchState(config=config, subjects=subjects)
    # Resumed subjects are seeded as results, not as work, so the cohort CSV
    # this run writes covers everyone -- not just the tail.
    batch_state.results.extend(_results_from_markers(resumed, config))

    renderer = render.TerminalRenderer(quiet=args.quiet)
    runner = BatchRunner(batch_state)
    if args.fail_fast:
        runner = _make_fail_fast(runner)

    interrupted = _install_sigint_handler(runner)

    with LogFileSink(config.output_dir, config.output_config) as sink:
        runner.progress_callback = sink.wrap(renderer.handle)
        runner.run_batch()

    if interrupted():
        print(f"\nInterrupted. {render.summarize(batch_state)}", file=sys.stderr)
        return EXIT_INTERRUPTED

    return EXIT_FAILURES if batch_state.failed_count else EXIT_OK


def _make_fail_fast(runner):
    """
    Make ``runner`` stop at the first subject failure.

    Off by default, matching ``BatchRunner``'s continue-on-error, because one
    subject failing on its own data should not cost the other 199. It is worth
    having because the opposite case is just as common: a bad protocol fails all
    200 identically, and watching that happen for six hours helps nobody.

    Implemented by wrapping the per-subject step rather than by threading a flag
    through the engine -- the policy is the front end's, so it lives here.
    """
    original = runner._process_single_subject

    def _step(*args, **kwargs):
        result = original(*args, **kwargs)
        if result.status == "failed":
            runner.cancel()
        return result

    runner._process_single_subject = _step
    return runner


def _install_sigint_handler(runner):
    """
    Make Ctrl-C cancel the batch cleanly instead of killing the process.

    ``run_batch`` already handles cancellation properly: the loop breaks,
    remaining subjects are marked skipped, and the results CSV is still written
    with the finished subjects' numbers. Dying on the signal instead would throw
    those away. A second Ctrl-C restores the default handler's behaviour, so an
    unresponsive run is never un-killable.
    """
    state = {"seen": False}
    previous = signal.getsignal(signal.SIGINT)

    def _handler(signum, frame):
        if state["seen"]:
            signal.signal(signal.SIGINT, previous)
            raise KeyboardInterrupt
        state["seen"] = True
        print(
            "\nCancelling after the current subject (Ctrl-C again to abort now)...",
            file=sys.stderr,
        )
        runner.cancel()

    try:
        signal.signal(signal.SIGINT, _handler)
    except ValueError:
        # Not on the main thread (e.g. under a test runner): cancellation by
        # signal is simply unavailable, which is not a reason to refuse the run.
        pass

    return lambda: state["seen"]
