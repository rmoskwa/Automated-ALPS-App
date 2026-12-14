"""
The fitted-maps folder: the read-only input of an ROI-only run.

Three things live here, all Qt-free:

* :func:`inspect_fitted_maps` looks at a folder and reports, as plain data, each
  file the run needs as found, missing or ambiguous, and whether an existing
  registration warp will be reused. A folder without a warp must hold the
  preprocessed DWI and its gradients instead, which registration reads in
  place to build the brain mask. It reads names only, so a front end can call
  it on every keystroke.
* :func:`check_fitted_run` is the refusal both front ends reach before anything
  is written: an incomplete or ambiguous folder, or an output directory that
  would put results into the source.
* :func:`import_fitted_maps` copies the maps into a subject's output folder under
  the pipeline's own names, so the result is indistinguishable from the results
  folder of a run that started from raw DWI.

Files are found by suffix (``*_FA.nii.gz``), whatever precedes it. A suffix that
matches more than one file is ambiguous and refused, never resolved by taking
the first.
"""

import glob
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import results_layout
from .state import BrainMaskSource

if TYPE_CHECKING:
    from .state import BatchConfig, PipelineState

FOUND = "found"
MISSING = "missing"
AMBIGUOUS = "ambiguous"

# Each fitted map's suffix, and the PipelineState attribute holding the path it
# is imported to. Every run needs the first group; the second is needed only
# when the ALPS method computes ALPS-PAS.
_ALWAYS = {"FA": "fa_path", "tensor": "tensor_path", "V1": "v1_path"}
_PAS_ONLY = {"L2": "l2_path", "L3": "l3_path", "V2": "v2_path", "V3": "v3_path"}
_STATE_PATHS = {**_ALWAYS, **_PAS_ONLY}
_PAS_METHODS = (results_layout.METHOD_PAS, results_layout.METHOD_BOTH)

_MAP_GLOB = "*_{suffix}.nii.gz"
# What registration reads when the folder brings no warp: the preprocessed DWI
# and its gradients, under the names preprocessing writes them.
_REGISTRATION_INPUT_GLOBS = {
    "dwi_preproc": "*_dwi_preproc.nii.gz",
    "bvecs_preproc": "*_bvecs_preproc",
    "bvals_preproc": "*_bvals_preproc",
}
_INVERSE_WARP_LABEL = "registration warp"
_TRANSFORMED_GLOB = "{prefix}_*_transformed.nii.gz"


class FittedMapsError(Exception):
    """A fitted-maps folder cannot start an ROI-only run. The message says why."""


@dataclass(frozen=True)
class FittedFile:
    """One file an ROI-only run looks for, and what the folder holds for it."""

    suffix: str
    pattern: str  # the glob, relative to the fitted-maps folder
    status: str  # FOUND, MISSING or AMBIGUOUS
    path: str | None = None  # set only when FOUND
    matches: tuple[str, ...] = ()  # every match; more than one when AMBIGUOUS


@dataclass(frozen=True)
class FittedMapsInspection:
    """What :func:`inspect_fitted_maps` found, as plain data."""

    folder: str
    files: tuple[FittedFile, ...]  # the maps the ALPS method requires, in order
    warp: FittedFile
    brain_mask: FittedFile  # optional: a run goes ahead without one
    # The preprocessed DWI, bvecs and bvals, in that order, when the folder has
    # no warp and the run must register; empty otherwise.
    registration_inputs: tuple[FittedFile, ...] = ()

    @property
    def brain_mask_path(self) -> str | None:
        """The brain mask to import, or None when there is none or more than one."""
        return self.brain_mask.path

    @property
    def reuses_warp(self) -> bool:
        """True when the folder holds exactly one inverse warp."""
        return self.warp.status == FOUND

    @property
    def brain_mask_source(self) -> BrainMaskSource | None:
        """The series registration masks from; None when a warp is reused or one is not found."""
        found = {f.suffix: f.path for f in self.registration_inputs if f.path}
        if len(found) < len(_REGISTRATION_INPUT_GLOBS):
            return None
        return BrainMaskSource(
            dwi=found["dwi_preproc"], bvecs=found["bvecs_preproc"], bvals=found["bvals_preproc"]
        )

    @property
    def ok(self) -> bool:
        """
        True when the folder can start a run: every required map was found, and
        so was either one warp to reuse or the three files registration reads.
        """
        if not all(f.status == FOUND for f in self.files):
            return False
        return self.reuses_warp or self.brain_mask_source is not None


def required_suffixes(alps_method: str) -> tuple[str, ...]:
    """The map suffixes ``alps_method`` needs, in report order."""
    if alps_method in _PAS_METHODS:
        return (*_ALWAYS, *_PAS_ONLY)
    return tuple(_ALWAYS)


def _look_for(folder: str, suffix: str, pattern: str) -> FittedFile:
    matches = tuple(sorted(glob.glob(os.path.join(glob.escape(folder), pattern))))
    if len(matches) == 1:
        return FittedFile(suffix, pattern, FOUND, path=matches[0], matches=matches)
    return FittedFile(suffix, pattern, AMBIGUOUS if matches else MISSING, matches=matches)


def inspect_fitted_maps(folder: str, alps_method: str) -> FittedMapsInspection:
    """
    Report what ``folder`` holds for an ROI-only run using ``alps_method``.

    Never raises: a folder that does not exist reports every file missing.
    """
    files = tuple(
        _look_for(folder, suffix, _MAP_GLOB.format(suffix=suffix))
        for suffix in required_suffixes(alps_method)
    )
    reg = results_layout.REGISTRATION_DIR
    warp = _look_for(
        folder, _INVERSE_WARP_LABEL, os.path.join(reg, results_layout.inverse_warp_glob())
    )
    mask = _look_for(folder, "brain_mask", os.path.join(reg, results_layout.brain_mask_glob()))
    registration_inputs: tuple[FittedFile, ...] = ()
    if warp.status == MISSING:
        registration_inputs = tuple(
            _look_for(folder, suffix, pattern)
            for suffix, pattern in _REGISTRATION_INPUT_GLOBS.items()
        )
    return FittedMapsInspection(
        folder=folder,
        files=files,
        warp=warp,
        brain_mask=mask,
        registration_inputs=registration_inputs,
    )


def _problems(inspection: FittedMapsInspection) -> list[str]:
    """One line per reason ``inspection`` cannot start a run."""
    lines = []
    # A missing warp is not itself a problem: the run registers instead, and
    # what that needs is in registration_inputs.
    required = [*inspection.files, *inspection.registration_inputs]
    if inspection.warp.status == AMBIGUOUS:
        required.append(inspection.warp)
    for item in required:
        if item.status == MISSING:
            lines.append(f"  missing: {item.pattern}")
        elif item.status == AMBIGUOUS:
            names = ", ".join(os.path.basename(m) for m in item.matches)
            lines.append(f"  ambiguous: {item.pattern} matches {names}")
    if any(f.status != FOUND for f in inspection.registration_inputs):
        lines.append(
            f"  (the folder has no {inspection.warp.pattern} to reuse, so the run must "
            "register, which reads the preprocessed DWI and its gradients)"
        )
    return lines


def _require_usable(inspection: FittedMapsInspection) -> None:
    if not inspection.ok:
        raise FittedMapsError(
            "\n".join(
                [
                    f"The fitted-maps folder {inspection.folder} cannot start an ROI-only run:",
                    *_problems(inspection),
                ]
            )
        )


def _is_within(path: str, folder: str) -> bool:
    """True when ``path`` is ``folder`` or lies inside it, symlinks resolved."""
    folder = os.path.realpath(folder)
    return os.path.commonpath([folder, os.path.realpath(path)]) == folder


def check_fitted_run(config: "BatchConfig", subject_id: str) -> FittedMapsInspection:
    """
    Refuse an ROI-only run that cannot start, before anything is written.

    Raises
    ------
    FittedMapsError
        No fitted-maps folder was given; the output directory is the folder,
        inside it, or its parent (the folder is read-only input, and a parent
        would file the subject's results into the folder itself); the
        subject's own output folder resolves into it through a symlink; a required
        file is missing or ambiguous; or the folder has neither a registration
        warp nor the preprocessed DWI and gradients to compute one from.
    """
    if not config.fitted_dir:
        raise FittedMapsError("An ROI-only run needs a fitted-maps folder.")

    folder = os.path.realpath(config.fitted_dir)
    output = os.path.realpath(config.output_dir)
    subject_dir = os.path.join(output, subject_id)
    if (
        _is_within(output, folder)
        or output == os.path.dirname(folder)
        or _is_within(subject_dir, folder)
    ):
        raise FittedMapsError(
            f"The output directory {config.output_dir} would put results into the "
            f"fitted-maps folder {config.fitted_dir}: it is that folder, inside it, its "
            "parent, or linked to it. The fitted-maps folder is never written to; choose "
            "an output directory elsewhere."
        )

    inspection = inspect_fitted_maps(config.fitted_dir, config.alps_method)
    _require_usable(inspection)
    return inspection


def import_fitted_maps(state: "PipelineState", log: Callable[[str], None]) -> FittedMapsInspection:
    """
    Copy the fitted maps in ``state.fitted_dir`` into the subject's output folder.

    Each map is renamed to ``{subject_id}_{suffix}.nii.gz`` (the paths
    ``state.setup_output_paths`` resolved). Copy is by protocol, not by folder
    contents: the ALPS-PAS maps are imported only when the ALPS method needs
    them, because adaptive placement penalises crossing fibres whenever L2 and
    L3 exist, and an ALPS-LAB result must not depend on what else the folder
    happens to hold. For the same reason anything this function could have
    imported but did not -- left by an earlier run into the same output folder --
    is removed, along with transformed templates made from an earlier warp.

    When the folder holds a warp, it and the brain mask (when present) are
    copied too. When it does not, nothing is brought into the registration
    subfolder: ``state.brain_mask_source`` is pointed at the folder's
    preprocessed DWI and gradients, which registration reads where they are.
    The fitted-maps folder itself is only read.

    Returns
    -------
    FittedMapsInspection
        What was imported; ``reuses_warp`` says whether registration must run.

    Raises
    ------
    FittedMapsError
        The folder no longer passes inspection.
    """
    inspection = inspect_fitted_maps(state.fitted_dir or "", state.alps_method)
    _require_usable(inspection)

    log(f"Importing fitted maps from {inspection.folder}")

    copies = {f.path: getattr(state, _STATE_PATHS[f.suffix]) for f in inspection.files}
    if inspection.reuses_warp:
        copies[inspection.warp.path] = state.inverse_warp_path
        if inspection.brain_mask_path:
            copies[inspection.brain_mask_path] = state.brain_mask_path
        elif inspection.brain_mask.status == AMBIGUOUS:
            log("  More than one brain mask in the folder; none imported")
    state.brain_mask_source = inspection.brain_mask_source

    reg_dir = os.path.dirname(state.inverse_warp_path)
    os.makedirs(reg_dir, exist_ok=True)

    importable = [getattr(state, attr) for attr in _STATE_PATHS.values()]
    importable += [state.brain_mask_path, state.inverse_warp_path]
    stale = [path for path in importable if path not in copies.values()]
    stale += glob.glob(
        os.path.join(glob.escape(reg_dir), _TRANSFORMED_GLOB.format(prefix=state.output_prefix))
    )
    for path in stale:
        if os.path.exists(path):
            os.remove(path)
            log(f"  Removed {os.path.basename(path)} left by an earlier run")

    for source, destination in copies.items():
        shutil.copyfile(source, destination)
        log(f"  {os.path.basename(source)} -> {os.path.basename(destination)}")
    return inspection
