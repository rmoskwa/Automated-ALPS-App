"""
The fitted inputs: the read-only input of an ROI-only run.

The fitted inputs are one file per role (:data:`ROLES`), each its own path. Five
things live here, all Qt-free:

* :func:`discover_fitted_inputs` searches a fitted-maps folder with one name
  pattern (a glob) per role and reports each role as found, missing or
  ambiguous. It reads names only. A front end that starts from a folder turns
  the result into the role -> path mapping a run takes.
  :func:`expand_fitted_folders` turns a picked folder into the subject folders
  it stands for. These two are the only code that globs.
* :func:`inspect_fitted_inputs` looks at such a mapping and reports, as plain
  data, the required roles that have no path, whether a registration warp will
  be reused, and what is wrong with the headers of the maps. Without a warp the
  run needs the preprocessed DWI and its gradients instead, which registration
  reads in place to build the brain mask. It reads headers, never voxel data,
  and never globs.
* :func:`check_fitted_run` is the refusal both front ends reach before anything
  is written: one subject's incomplete fitted inputs, a failed header check, or
  an output directory that would put results into a directory a selected file
  is in. :func:`check_fitted_subjects` is the batch route's: that refusal for
  every subject, and no subject's results in another subject's inputs.
* :func:`import_fitted_maps` copies the maps into a subject's output folder under
  the pipeline's own names, so the result is indistinguishable from the results
  folder of a run that started from raw DWI. A tensor in FSL component order is
  rewritten into MRtrix order on the way.
* :func:`check_tensor_order` reads the imported tensor inside the brain mask and
  refuses one whose volumes are not in MRtrix component order, which would
  otherwise give wrong ALPS-LAB values without an error: a tensor whose order
  was declared wrongly.

A name pattern that matches more than one file is ambiguous and refused, never
resolved by taking the first.
"""

import glob
import gzip
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import nibabel as nib
import numpy as np
from nibabel.filebasedimages import ImageFileError

from . import results_layout
from .constants import (
    FSL_TO_MRTRIX_VOLUMES,
    TENSOR_COMPONENTS,
    TENSOR_ORDER_FSL,
    TENSOR_ORDER_MRTRIX,
)
from .state import BrainMaskSource

if TYPE_CHECKING:
    from .discovery import SubjectFiles
    from .state import BatchConfig, PipelineState

FOUND = "found"
MISSING = "missing"
AMBIGUOUS = "ambiguous"

# Each fitted map's role, and the PipelineState attribute holding the path it
# is imported to. Every run needs the first group; the second is needed only
# when the ALPS method computes ALPS-PAS.
_ALWAYS = {"FA": "fa_path", "tensor": "tensor_path", "V1": "v1_path"}
_PAS_ONLY = {"L2": "l2_path", "L3": "l3_path", "V2": "v2_path", "V3": "v3_path"}
_STATE_PATHS = {**_ALWAYS, **_PAS_ONLY}
_PAS_METHODS = (results_layout.METHOD_PAS, results_layout.METHOD_BOTH)

WARP = "warp"
BRAIN_MASK = "brain_mask"
# What registration reads when the fitted inputs bring no warp: the
# preprocessed DWI and its gradients.
_REGISTRATION_INPUTS = ("dwi_preproc", "bvecs_preproc", "bvals_preproc")

#: The roles a run reads but can go without. The warp is not one: it is read
#: only by a run that reuses it.
OPTIONAL_ROLES = (BRAIN_MASK,)

#: Every role a fitted input can fill, in report order.
ROLES: tuple[str, ...] = (*_STATE_PATHS, WARP, BRAIN_MASK, *_REGISTRATION_INPUTS)

#: Each role's default name pattern: the name the pipeline itself writes, as a
#: glob relative to the fitted-maps folder.
DEFAULT_PATTERNS: dict[str, str] = {
    **{role: f"*_{role}.nii.gz" for role in _STATE_PATHS},
    WARP: f"{results_layout.REGISTRATION_DIR}/{results_layout.inverse_warp_glob()}",
    BRAIN_MASK: f"{results_layout.REGISTRATION_DIR}/{results_layout.brain_mask_glob()}",
    "dwi_preproc": "*_dwi_preproc.nii.gz",
    "bvecs_preproc": "*_bvecs_preproc",
    "bvals_preproc": "*_bvals_preproc",
}

# How many volumes a map must hold, and what to call it. The tensor is the six
# unique components; an eigenvector map is one vector per voxel.
_VOLUMES = {
    "tensor": (6, "the tensor"),
    "V1": (3, "an eigenvector map"),
    "V2": (3, "an eigenvector map"),
    "V3": (3, "an eigenvector map"),
}

# The tensor-order check looks inside FA above this, where tissue is, ...
_ORDER_CHECK_FA = 0.2
# ... and there asks that volumes 1 and 2 be positive in at least this share
# of voxels, with a median within this factor of volume 0's.
_ORDER_CHECK_POSITIVE_SHARE = 0.9
_ORDER_CHECK_MAGNITUDE_FACTOR = 4.0
# How far two affines may differ, element by element, and still be one grid.
_AFFINE_TOLERANCE = 1e-3
_TRANSFORMED_GLOB = "{prefix}_*_transformed.nii.gz"
_GZIP_MAGIC = b"\x1f\x8b"
# zlib's own default, not Python's 9: far quicker on a large warp, little bigger.
_GZIP_LEVEL = 6


class FittedMapsError(Exception):
    """The fitted inputs cannot start an ROI-only run. The message says why."""


def map_roles(alps_method: str) -> tuple[str, ...]:
    """The maps ``alps_method`` needs, in report order."""
    if alps_method in _PAS_METHODS:
        return (*_ALWAYS, *_PAS_ONLY)
    return tuple(_ALWAYS)


def run_roles(alps_method: str, reuses_warp: bool) -> tuple[str, ...]:
    """
    The roles a run using ``alps_method`` reads, in report order.

    The maps the method needs, always. When the warp is reused, the warp and
    the brain mask too; when it is not, the preprocessed DWI and gradients that
    registration reads instead. Everything but the brain mask
    (:data:`OPTIONAL_ROLES`) is required.
    """
    registration = (WARP, BRAIN_MASK) if reuses_warp else _REGISTRATION_INPUTS
    return (*map_roles(alps_method), *registration)


@dataclass(frozen=True)
class FittedFile:
    """One role discovery looked for, and what the fitted-maps folder holds for it."""

    role: str
    pattern: str  # the name pattern, a glob relative to the fitted-maps folder
    status: str  # FOUND, MISSING or AMBIGUOUS
    path: str | None = None  # set only when FOUND
    matches: tuple[str, ...] = ()  # every match; more than one when AMBIGUOUS


@dataclass(frozen=True)
class FittedDiscovery:
    """What :func:`discover_fitted_inputs` found, as plain data."""

    folder: str
    alps_method: str
    # One per role the ALPS method can read, in ROLES order.
    files: tuple[FittedFile, ...]

    def __getitem__(self, role: str) -> FittedFile:
        return next(f for f in self.files if f.role == role)

    @property
    def paths(self) -> dict[str, str]:
        """The fitted inputs the folder gives: each found role and its path."""
        return {f.role: f.path for f in self.files if f.path is not None}

    @property
    def maps(self) -> tuple[FittedFile, ...]:
        """The maps the ALPS method requires, in order."""
        return tuple(self[role] for role in map_roles(self.alps_method))

    @property
    def warp(self) -> FittedFile:
        return self[WARP]

    @property
    def brain_mask(self) -> FittedFile:
        """Optional: a run goes ahead without one."""
        return self[BRAIN_MASK]

    @property
    def reuses_warp(self) -> bool:
        """True when the folder holds exactly one inverse warp."""
        return self.warp.status == FOUND

    @property
    def registration_inputs(self) -> tuple[FittedFile, ...]:
        """
        The preprocessed DWI, bvecs and bvals, in that order, when the folder
        has no warp and the run must register; empty otherwise.
        """
        if self.warp.status != MISSING:
            return ()
        return tuple(self[role] for role in _REGISTRATION_INPUTS)

    @property
    def blocking(self) -> tuple[FittedFile, ...]:
        """
        The files that keep the folder from starting a run, in order: each
        required one that is missing or ambiguous. A missing warp is not among
        them (the run registers instead, from ``registration_inputs``); more
        than one warp is.
        """
        required = [*self.maps, *self.registration_inputs]
        if self.warp.status == AMBIGUOUS:
            required.append(self.warp)
        return tuple(f for f in required if f.status != FOUND)

    @property
    def complete(self) -> bool:
        """True when every file the run requires was found, exactly once."""
        return not self.blocking


def _look_for(folder: str, role: str, pattern: str) -> FittedFile:
    matches = tuple(sorted(glob.glob(os.path.join(glob.escape(folder), pattern))))
    if len(matches) == 1:
        return FittedFile(role, pattern, FOUND, path=matches[0], matches=matches)
    return FittedFile(role, pattern, AMBIGUOUS if matches else MISSING, matches=matches)


def discover_fitted_inputs(
    folder: str, alps_method: str, patterns: Mapping[str, str] | None = None
) -> FittedDiscovery:
    """
    Search ``folder`` for the fitted inputs of a run using ``alps_method``.

    ``patterns`` gives a name pattern for any role; a role it leaves out is
    looked for under its :data:`DEFAULT_PATTERNS` entry. A pattern is a glob
    relative to ``folder``, whose own name is taken literally. The ALPS-PAS
    maps are looked for only when the method reads them.

    Reads names only. Never raises: a folder that does not exist reports every
    role missing.
    """
    patterns = {**DEFAULT_PATTERNS, **(patterns or {})}
    pas_skipped = set(_PAS_ONLY) - set(map_roles(alps_method))
    return FittedDiscovery(
        folder=folder,
        alps_method=alps_method,
        files=tuple(
            _look_for(folder, role, patterns[role]) for role in ROLES if role not in pas_skipped
        ),
    )


def expand_fitted_folders(
    folder: str, patterns: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """
    The fitted-maps folders a picked ``folder`` stands for, one subject each.

    When the FA name pattern matches in ``folder`` itself, it is the one
    subject folder. Otherwise every folder directly inside it is one, in name
    order, whether or not anything matches in it: a subject named entirely
    another way is listed with its issue, never dropped (PRD 0031 decision 6).
    A folder with no FA and no folder inside it is itself the one, for the same
    reason. One that does not exist is none.

    Reads names only, and never raises.
    """
    if not os.path.isdir(folder):
        return ()
    fa_pattern = {**DEFAULT_PATTERNS, **(patterns or {})}["FA"]
    if _look_for(folder, "FA", fa_pattern).matches:
        return (folder,)
    try:
        inside = sorted(entry.path for entry in os.scandir(folder) if entry.is_dir())
    except OSError:
        inside = []
    return tuple(inside) or (folder,)


@dataclass(frozen=True)
class HeaderProblem:
    """One fitted input whose header, or absence, rules the run out."""

    path: str
    message: str  # one line, opening with the file's name


@dataclass(frozen=True)
class FittedInputsInspection:
    """What :func:`inspect_fitted_inputs` found, as plain data."""

    # The fitted inputs the run reads, in ROLES order: the maps the ALPS method
    # requires, then the warp and brain mask when a warp is reused, or the
    # preprocessed DWI and gradients when it is not.
    inputs: dict[str, str] = field(default_factory=dict)
    # The required roles that have no path, in ROLES order.
    missing: tuple[str, ...] = ()
    # What the headers of the maps rule out: a map on another grid, one with
    # the wrong number of volumes, or one that cannot be read. Also any other
    # selected file that is not there.
    header_problems: tuple[HeaderProblem, ...] = ()

    @property
    def reuses_warp(self) -> bool:
        """True when the warp role has a path: registration will not run."""
        return WARP in self.inputs

    @property
    def brain_mask_path(self) -> str | None:
        """The brain mask to import, or None when there is none."""
        return self.inputs.get(BRAIN_MASK)

    @property
    def brain_mask_source(self) -> BrainMaskSource | None:
        """The series registration masks from; None when a warp is reused or one is not given."""
        if self.reuses_warp or any(role not in self.inputs for role in _REGISTRATION_INPUTS):
            return None
        return BrainMaskSource(
            dwi=self.inputs["dwi_preproc"],
            bvecs=self.inputs["bvecs_preproc"],
            bvals=self.inputs["bvals_preproc"],
        )

    @property
    def ok(self) -> bool:
        """
        True when the fitted inputs can start a run: every required map has a
        path and a sound header, and so does either a warp to reuse or the
        three files registration reads.
        """
        return not self.missing and not self.header_problems


class _Header(NamedTuple):
    """What the header checks read from one map."""

    name: str
    shape: tuple[int, ...]
    affine: np.ndarray


def _dimensions(shape: tuple[int, ...]) -> str:
    return "x".join(str(n) for n in shape)


def _check_headers(inputs: Mapping[str, str]) -> tuple[HeaderProblem, ...]:
    """
    The header problems among the maps in ``inputs``, and each other file in it
    that does not exist.

    The grid every map must share is that of the first readable one.
    """
    problems: list[HeaderProblem] = []
    reference: _Header | None = None  # the first readable map
    for role, path in inputs.items():
        name = os.path.basename(path)
        if role not in _STATE_PATHS:
            if not os.path.isfile(path):
                problems.append(HeaderProblem(path, f"{name} is not a file ({path})"))
            continue
        found: list[str] = []
        try:
            image = nib.load(path)
            header = _Header(name, tuple(image.shape), image.affine)
        except (ImageFileError, OSError, EOFError, ValueError):
            problems.append(HeaderProblem(path, f"{name} is not a readable NIfTI image"))
            continue

        if role in _VOLUMES:
            volumes, what = _VOLUMES[role]
            if header.shape[3:] != (volumes,):
                found.append(
                    f"has dimensions {_dimensions(header.shape)}; {what} holds {volumes} volumes"
                )

        if reference is None:
            reference = header
        elif header.shape[:3] != reference.shape[:3]:
            found.append(
                f"is on a different grid from {reference.name}: "
                f"{_dimensions(header.shape[:3])} against {_dimensions(reference.shape[:3])}"
            )
        elif not np.allclose(header.affine, reference.affine, atol=_AFFINE_TOLERANCE):
            found.append(
                f"is on a different grid from {reference.name}: "
                "same dimensions, another position, orientation or voxel size"
            )
        problems += [HeaderProblem(path, f"{name} {text}") for text in found]
    return tuple(problems)


def inspect_fitted_inputs(inputs: Mapping[str, str], alps_method: str) -> FittedInputsInspection:
    """
    Report whether the fitted ``inputs`` (role -> path) can start an ROI-only
    run using ``alps_method``.

    A role with no path, or an empty one, is not given. A warp with a path is
    reused, and then the preprocessed DWI and gradients are not read; without
    one they are required, and a brain mask is not read. Maps the method does
    not need are not read either.

    Works from the paths alone and never globs. Never raises.
    """
    given = {role: inputs[role] for role in ROLES if inputs.get(role)}
    read = run_roles(alps_method, reuses_warp=WARP in given)
    used = {role: given[role] for role in read if role in given}
    return FittedInputsInspection(
        inputs=used,
        missing=tuple(r for r in read if r not in given and r not in OPTIONAL_ROLES),
        header_problems=_check_headers(used),
    )


def _discovery_problems(discovery: FittedDiscovery) -> list[str]:
    """One line per file that keeps ``discovery``'s folder from starting a run."""
    lines = []
    for item in discovery.blocking:
        if item.status == MISSING:
            lines.append(f"  missing: {item.pattern}")
        else:
            names = ", ".join(os.path.basename(m) for m in item.matches)
            lines.append(f"  ambiguous: {item.pattern} matches {names}")
    if any(f.status != FOUND for f in discovery.registration_inputs):
        lines.append(
            f"  (the folder has no {discovery.warp.pattern} to reuse, so the run must "
            "register, which reads the preprocessed diffusion data and its gradients)"
        )
    return lines


def _missing_problems(inspection: FittedInputsInspection) -> list[str]:
    """One line per required role ``inspection`` found no path for."""
    lines = [f"  missing: {role}" for role in inspection.missing]
    if any(role in inspection.missing for role in _REGISTRATION_INPUTS):
        lines.append(
            "  (there is no warp to reuse, so the run must register, which reads the "
            "preprocessed diffusion data and its gradients)"
        )
    return lines


def _require_usable(
    inspection: FittedInputsInspection, discovery: FittedDiscovery | None = None
) -> None:
    """
    Raise unless ``inspection`` passed and ``discovery``, when the inputs came
    from a folder, left nothing required missing or ambiguous.

    With a discovery the refusal is worded the way the folder's user thinks: by
    folder and name pattern, and naming the matches of an ambiguous one.
    """
    if discovery is not None:
        heading = f"The fitted-maps folder {discovery.folder} cannot start an ROI-only run:"
        lines = _discovery_problems(discovery)
    else:
        heading = "The fitted inputs cannot start an ROI-only run:"
        lines = _missing_problems(inspection)
    lines += [f"  {problem.message}" for problem in inspection.header_problems]
    if lines or not inspection.ok:
        raise FittedMapsError("\n".join([heading, *lines]))


def _is_within(path: str, folder: str) -> bool:
    """True when ``path`` is ``folder`` or lies inside it, symlinks resolved."""
    folder = os.path.realpath(folder)
    return os.path.commonpath([folder, os.path.realpath(path)]) == folder


def source_directories(inputs: Mapping[str, str]) -> tuple[str, ...]:
    """Every distinct directory holding one of the fitted ``inputs``, in ROLES order."""
    folders = (os.path.dirname(os.path.abspath(inputs[r])) for r in ROLES if inputs.get(r))
    return tuple(dict.fromkeys(folders))


def output_enters_fitted_inputs(
    output_dir: str, inputs: Mapping[str, str], subject_id: str
) -> str | None:
    """
    The first directory holding a fitted input that a run into ``output_dir``
    would put results into, or None when there is none.

    That is: the output directory is that directory, inside it, or its parent
    (which could file the subject's results into the directory itself), or the
    subject's own output folder resolves into it through a symlink. None while
    the output directory is still empty, so a front end can ask on every form
    change without an empty field reading as the working directory.
    """
    if not output_dir:
        return None
    output = os.path.realpath(output_dir)
    for source in source_directories(inputs):
        folder = os.path.realpath(source)
        if (
            _is_within(output, folder)
            or output == os.path.dirname(folder)
            or _is_within(os.path.join(output, subject_id), folder)
        ):
            return source
    return None


def check_fitted_run(
    config: "BatchConfig", subject: "SubjectFiles", discovery: FittedDiscovery | None = None
) -> FittedInputsInspection:
    """
    Refuse an ROI-only run that cannot start for ``subject``, before anything is written.

    Works from ``subject.fitted_inputs`` and never globs; a run of several
    subjects asks once for each. A front end that
    filled them from a fitted-maps folder passes its ``discovery`` too: more
    than one warp in the folder is then refused as well (ambiguity left the
    role without a path, which for the warp would otherwise read as "no warp,
    register"), and the refusal is worded by folder and name pattern.

    Raises
    ------
    FittedMapsError
        The output directory is a directory holding a fitted input, inside it,
        or its parent (every such directory is read-only input, and a parent
        could file the subject's results into it); the subject's own output
        folder resolves into one through a symlink; a required role has no
        path, or was ambiguous in ``discovery``; a map's header fails a check;
        or there is neither a registration warp nor the preprocessed DWI and
        gradients to compute one from.
    """
    inputs = subject.fitted_inputs
    entered = output_enters_fitted_inputs(config.output_dir, inputs, subject.subject_id)
    # Folder wording only when the directory entered is the folder's own: a
    # front end may have laid files from elsewhere over the discovery.
    if entered is not None and discovery is not None and _is_within(entered, discovery.folder):
        raise FittedMapsError(
            f"The output directory {config.output_dir} would put results into the "
            f"fitted-maps folder {discovery.folder}: it is that folder, inside it, its "
            "parent, or linked to it. The fitted-maps folder is never written to; choose "
            "an output directory elsewhere."
        )
    if entered is not None:
        raise FittedMapsError(
            f"The output directory {config.output_dir} would put results into "
            f"{entered}, which holds fitted inputs: it is that folder, inside it, its "
            "parent, or linked to it. A folder holding fitted inputs is never written to; "
            "choose an output directory elsewhere."
        )

    inspection = inspect_fitted_inputs(inputs, config.alps_method)
    _require_usable(inspection, discovery)
    return inspection


def check_fitted_subjects(config: "BatchConfig", subjects: Sequence["SubjectFiles"]) -> None:
    """
    Refuse an ROI-only run over ``subjects`` that cannot start, before anything is written.

    :func:`check_fitted_run` for every subject, each against its own fitted
    inputs, and then across subjects: no subject's output folder may resolve,
    through a symlink, into a directory holding another subject's fitted inputs.

    Raises
    ------
    FittedMapsError
        Any subject is refused by :func:`check_fitted_run`, or one subject's
        results would be put into a directory holding another's fitted inputs.
    """
    for subject in subjects:
        check_fitted_run(config, subject)

    if not config.output_dir:
        return
    output = os.path.realpath(config.output_dir)
    output_folders = {
        s.subject_id: os.path.realpath(os.path.join(output, s.subject_id)) for s in subjects
    }
    for subject in subjects:
        for source in source_directories(subject.fitted_inputs):
            folder = os.path.realpath(source)
            for subject_id, output_folder in output_folders.items():
                if os.path.commonpath([folder, output_folder]) == folder:
                    raise FittedMapsError(
                        f"The output directory {config.output_dir} would put the results of "
                        f"{subject_id} into {source}, which holds fitted inputs of "
                        f"{subject.subject_id}: {subject_id}'s output folder is linked to it. "
                        "A folder holding fitted inputs is never written to; choose an "
                        "output directory elsewhere."
                    )


def import_fitted_maps(
    state: "PipelineState", log: Callable[[str], None]
) -> FittedInputsInspection:
    """
    Copy the fitted maps in ``state.fitted_inputs`` into the subject's output folder.

    Each map is renamed to ``{subject_id}_{role}.nii.gz`` (the paths
    ``state.setup_output_paths`` resolved); an uncompressed ``.nii`` source is
    gzip-compressed on the way, so the copy is what its name says. A tensor
    whose ``state.tensor_order`` is FSL is not copied but rewritten, its volumes
    put into MRtrix component order, so everything after the import reads one
    order. Copy is by protocol, not by what
    was selected: the ALPS-PAS maps are imported only when the ALPS method
    needs them, because adaptive placement penalises crossing fibres whenever
    L2 and L3 exist, and an ALPS-LAB result must not depend on what else the
    fitted inputs happen to hold. For the same reason anything this function
    could have imported but did not -- left by an earlier run into the same
    output folder -- is removed, along with transformed templates made from an
    earlier warp.

    When the fitted inputs include a warp, it and the brain mask (when given)
    are copied too. When they do not, nothing is brought into the registration
    subfolder: ``state.brain_mask_source`` is pointed at the preprocessed DWI
    and gradients, which registration reads where they are. Every source path
    is logged; the directories they are in are only read.

    Returns
    -------
    FittedInputsInspection
        What was imported; ``reuses_warp`` says whether registration must run.

    Raises
    ------
    FittedMapsError
        The fitted inputs no longer pass inspection.
    """
    inspection = inspect_fitted_inputs(state.fitted_inputs, state.alps_method)
    _require_usable(inspection)

    log("Importing fitted inputs:")
    for role, path in inspection.inputs.items():
        log(f"  {role}: {path}")

    # Destination -> source: two roles may be given one file, and each still
    # gets its own copy.
    copies = {
        getattr(state, _STATE_PATHS[role]): inspection.inputs[role]
        for role in map_roles(state.alps_method)
    }
    if inspection.reuses_warp:
        copies[state.inverse_warp_path] = inspection.inputs[WARP]
        if inspection.brain_mask_path:
            copies[state.brain_mask_path] = inspection.brain_mask_path
    state.brain_mask_source = inspection.brain_mask_source

    reg_dir = os.path.dirname(state.inverse_warp_path)
    os.makedirs(reg_dir, exist_ok=True)

    importable = [getattr(state, attr) for attr in _STATE_PATHS.values()]
    importable += [state.brain_mask_path, state.inverse_warp_path]
    stale = [path for path in importable if path not in copies]
    stale += glob.glob(
        os.path.join(glob.escape(reg_dir), _TRANSFORMED_GLOB.format(prefix=state.output_prefix))
    )
    for path in stale:
        if os.path.exists(path):
            os.remove(path)
            log(f"  Removed {os.path.basename(path)} left by an earlier run")

    reordered = state.tensor_path if state.tensor_order == TENSOR_ORDER_FSL else None
    for destination, source in copies.items():
        if destination == reordered:
            _write_mrtrix_order(source, destination)
            log(
                f"  {os.path.basename(source)} -> {os.path.basename(destination)} "
                "(FSL component order rewritten into MRtrix order)"
            )
        else:
            _copy_gzipped(source, destination)
            log(f"  {os.path.basename(source)} -> {os.path.basename(destination)}")
    return inspection


def _write_mrtrix_order(source: str, destination: str) -> None:
    """
    Write the FSL-ordered tensor ``source`` to ``destination`` in MRtrix order.

    Only the order of the six volumes changes: the voxel values, data type,
    affine and the rest of the header are the source's. The source is only read.
    """
    image = nib.load(source)
    data = np.asanyarray(image.dataobj)[..., list(FSL_TO_MRTRIX_VOLUMES)]
    nib.save(nib.Nifti1Image(data, image.affine, image.header), destination)


def _copy_gzipped(source: str, destination: str) -> None:
    """
    Copy ``source`` to ``destination``, a ``.nii.gz`` path, as gzip.

    A source that is gzip already is copied byte for byte; any other (an
    uncompressed ``.nii``) is compressed on the way. The source is only read.
    """
    with open(source, "rb") as src:
        compressed = src.read(len(_GZIP_MAGIC)) == _GZIP_MAGIC
        src.seek(0)
        opened = (
            open(destination, "wb")
            if compressed
            else gzip.open(destination, "wb", compresslevel=_GZIP_LEVEL)
        )
        with opened as dst:
            shutil.copyfileobj(src, dst)


def check_tensor_order(
    tensor_path: str,
    fa_path: str,
    mask_path: str | None,
    declared: str = TENSOR_ORDER_MRTRIX,
) -> None:
    """
    Refuse a tensor whose volumes are not in MRtrix component order.

    ``tensor_path`` is the imported tensor, and ``declared`` the order its
    source was said to be in: an FSL-ordered source has been rewritten into
    MRtrix order already, so a refusal means the declaration was wrong, and the
    message names the other order.

    MRtrix writes D11, D22, D33, D12, D13, D23, so volumes 0, 1 and 2 are the
    diagonal: positive, and of one magnitude. FSL writes Dxx, Dxy, Dxz, Dyy,
    Dyz, Dzz, which puts two off-diagonal components, signed and smaller, in
    volumes 1 and 2. The check is made inside the brain mask, where FA exceeds
    0.2 and the three volumes are finite; maps with no such voxel cannot be
    checked and pass.

    The mask matters: an FA map written without one (``tensor2metric`` with no
    ``-mask``) is high over much of the background noise, where the diagonal
    takes either sign. With ``mask_path`` None the check looks inside FA > 0.2
    alone, and may refuse such a map.

    Raises
    ------
    FittedMapsError
        Volume 0, 1 or 2 does not look like a diagonal component, and the
        message names the order other than ``declared`` as the likely cause;
        or the FA map
        is not a single volume, or the mask is not one volume on the FA map's
        grid, so there is no one region to look inside.
    """
    fa = nib.load(fa_path).get_fdata()
    grid = fa.shape[:3]
    if fa.size != np.prod(grid):
        raise FittedMapsError(
            f"{os.path.basename(fa_path)} has dimensions {_dimensions(fa.shape)}; "
            "an FA map holds one volume"
        )
    tissue = fa.reshape(grid) > _ORDER_CHECK_FA
    if mask_path is not None:
        mask = nib.load(mask_path).get_fdata()
        if mask.shape[:3] != grid or mask.size != np.prod(grid):
            raise FittedMapsError(
                f"{os.path.basename(mask_path)} has dimensions {_dimensions(mask.shape)}; "
                f"a brain mask is one volume on the FA map's grid, {_dimensions(grid)}"
            )
        tissue &= mask.reshape(grid) > 0
    diagonal = nib.load(tensor_path).get_fdata()[tissue][:, :3]
    diagonal = diagonal[np.isfinite(diagonal).all(axis=1)]
    if not len(diagonal):
        return

    medians = np.median(diagonal, axis=0)
    positive = np.mean(diagonal > 0, axis=0)
    ratios = medians / medians[0] if medians[0] > 0 else np.zeros(3)
    looks_diagonal = (positive >= _ORDER_CHECK_POSITIVE_SHARE) & (
        (ratios >= 1 / _ORDER_CHECK_MAGNITUDE_FACTOR) & (ratios <= _ORDER_CHECK_MAGNITUDE_FACTOR)
    )
    if looks_diagonal.all():
        return

    region = f"FA > {_ORDER_CHECK_FA}" + (" and the brain mask" if mask_path else "")
    found = "; ".join(
        f"volume {v} is positive in {positive[v]:.0%} of voxels, median {medians[v]:.2e}"
        for v in range(3)
    )
    mrtrix = ", ".join(TENSOR_COMPONENTS[TENSOR_ORDER_MRTRIX])
    fsl = ", ".join(TENSOR_COMPONENTS[TENSOR_ORDER_FSL])
    if declared == TENSOR_ORDER_FSL:
        what = (
            f"was declared to be in FSL component order ({fsl}), but rewritten into MRtrix "
            f"order ({mrtrix}) it does not look like a tensor."
        )
        cause = (
            "The likely cause is a tensor in MRtrix component order already: "
            "choose MRtrix3 tensor order and run again."
        )
    else:
        what = f"is not in MRtrix component order ({mrtrix})."
        cause = (
            f"The likely cause is FSL component order ({fsl}): "
            "choose FSL tensor order and run again."
        )
    raise FittedMapsError(
        f"{os.path.basename(tensor_path)} {what} Inside {region}, volumes 1 and 2 should be "
        f"positive and of the same magnitude as volume 0, but {found}. {cause}"
    )
