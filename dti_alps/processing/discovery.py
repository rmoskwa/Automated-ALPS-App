"""
File discovery and JSON sidecar parsing for batch processing.

This module provides functionality to automatically discover DWI files and
associated gradient/metadata files within subject folders, as well as
extract acquisition parameters from BIDS-format JSON sidecars.
"""

import json
import os
import re
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from glob import glob
from pathlib import Path

# The default subject-id depth: one path component, which is the folder basename.
# Reproduces the historical naming byte for byte (see :func:`subject_id_from_path`).
DEFAULT_ID_DEPTH = 1

# b-values below this count as b=0 when deciding whether a series holds any
# diffusion weighting at all. Matches ``b0_extraction.parse_bvals``.
B0_ONLY_THRESHOLD = 50.0

# The BIDS ``dir-<label>`` entity values this module can reverse.
_OPPOSITE_PE_LABEL = {"AP": "PA", "PA": "AP", "LR": "RL", "RL": "LR", "SI": "IS", "IS": "SI"}


class SubjectIdCollisionError(Exception):
    """
    Two or more discovered runs resolve to the same subject id.

    A hard error rather than a warning, because the id is the output directory
    name (``output_dir/<subject_id>``) *and* the key of every results-CSV row.
    Two runs sharing an id would write into the same folder and collapse to a
    single CSV row -- one subject's results silently overwritten by another's.

    Raised by :func:`check_unique_subject_ids`, which both front ends reach
    through ``BatchRunner.run_batch``.
    """


def subject_id_from_path(folder_path: str, id_depth: int = DEFAULT_ID_DEPTH) -> str:
    """
    Derive a subject id from the last ``id_depth`` components of ``folder_path``.

    ``id_depth=1`` (the default) is the folder basename -- the historical rule,
    reproduced byte for byte. Deeper values join the trailing components with
    ``_``, which is what makes a BIDS layout addressable: every
    ``sub-XX/ses-1/dwi`` folder is named ``dwi``, so at depth 1 an entire cohort
    would collapse onto one id.

    >>> subject_id_from_path("/bids/sub-01/ses-1/dwi")
    'dwi'
    >>> subject_id_from_path("/bids/sub-01/ses-1/dwi", 3)
    'sub-01_ses-1_dwi'
    >>> subject_id_from_path("/data/10_1003", 5)  # deeper than the path is long
    'data_10_1003'
    """
    parts = [p for p in Path(folder_path).parts if p not in ("/", "\\")]
    if not parts:
        return ""
    return "_".join(parts[-max(1, id_depth) :])


def dwi_stem(filepath: str) -> str:
    """
    The filename stem of ``filepath``, with imaging extensions removed.

    Handles double extensions like ``.nii.gz``, and sidecar files that embed the
    original ``.nii`` / ``.nii.gz`` inside their basename (e.g. Flywheel's
    ``<dwi>.nii.gz.flywheel.json``), so a sidecar's stem matches its DWI file's.

    >>> dwi_stem("/data/10_1003/DTI64_b1300.nii.gz")
    'DTI64_b1300'
    """
    filename = os.path.basename(filepath)
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    base = os.path.splitext(filename)[0]
    for nii_ext in (".nii.gz", ".nii"):
        idx = base.find(nii_ext)
        if idx >= 0:
            return base[:idx]
    return base


def is_b0_only(bval_path: str) -> bool:
    """
    Whether a b-value file describes a series with no diffusion weighting.

    Such a series cannot be a subject -- there is no tensor to fit -- so
    discovery sets it aside as a reverse phase-encoding reference instead of
    listing it as a run. This is how a BIDS ``dir-PA`` b=0 acquisition, which
    ships with its own ``.bval``/``.bvec``, is told apart from the DWI run it
    belongs to.

    An unreadable, empty, or non-numeric file is *not* b0-only: discovery then
    behaves as it always has and the problem surfaces where the file is used.
    """
    try:
        with open(bval_path) as f:
            bvals = [float(x) for x in f.read().split()]
    except (OSError, ValueError):
        return False
    return bool(bvals) and all(bval < B0_ONLY_THRESHOLD for bval in bvals)


def bids_reverse_pe_stem(stem: str) -> str | None:
    """
    The filename stem of the opposite-phase-encoding partner of a BIDS file.

    Swaps the ``dir-<label>`` entity for its reverse and leaves every other
    entity alone, preserving the label's case. ``None`` when the stem has no
    ``dir-`` entity or its label is not one of AP/PA, LR/RL, SI/IS.

    >>> bids_reverse_pe_stem("sub-01_ses-01_dir-AP_dwi")
    'sub-01_ses-01_dir-PA_dwi'
    >>> bids_reverse_pe_stem("sub-01_dwi") is None
    True
    """
    match = re.search(r"(?:^|_)dir-([A-Za-z]+)(?=_|$)", stem)
    if match is None:
        return None
    label = match.group(1)
    opposite = _OPPOSITE_PE_LABEL.get(label.upper())
    if opposite is None:
        return None
    if label.islower():
        opposite = opposite.lower()
    return stem[: match.start(1)] + opposite + stem[match.end(1) :]


def assign_subject_ids(subjects: list["SubjectFiles"], id_depth: int = DEFAULT_ID_DEPTH) -> None:
    """
    Set ``subject_id`` on every run in ``subjects``, in place.

    The sole owner of the runs-to-ids rule, so discovery and any later renaming
    (the GUI's id-depth control) cannot drift apart. Runs are grouped by
    ``folder_path`` and each group named on its own terms:

    - **One run in the folder** -- the folder *is* the subject, so the id is its
      trailing ``id_depth`` path components. This is what keeps identically
      named DWI files in sibling folders apart (``10_1003/DTI64.nii.gz`` vs
      ``10_1005/DTI64.nii.gz``).
    - **Several runs** -- the folder no longer identifies the subject, the DWI
      filename stem does. The stem is therefore the deepest identity component
      and any extra depth comes from the folder's *parents*: at depth 1 the id
      is the bare stem, at depth 2 it gains the folder name, and so on.

    Ids are derived from ``dwi_path``, never from the incoming ``subject_id``,
    so re-running at a new depth replaces the previous id rather than
    compounding it. That idempotence is what lets a caller hold a mutable list
    of runs and re-name it on every change.
    """
    by_folder: dict[str, list[SubjectFiles]] = {}
    for subject in subjects:
        by_folder.setdefault(subject.folder_path, []).append(subject)

    depth = max(1, id_depth)
    for folder, runs in by_folder.items():
        if len(runs) == 1:
            runs[0].subject_id = subject_id_from_path(folder, depth)
            continue

        # Depth 1 leaves the prefix empty, so the id is the bare stem.
        prefix = subject_id_from_path(folder, depth - 1) if depth > 1 else ""
        for subject in runs:
            stem = dwi_stem(subject.dwi_path or "")
            subject.subject_id = f"{prefix}_{stem}" if prefix else stem


def check_unique_subject_ids(subjects: list["SubjectFiles"]) -> None:
    """
    Raise :class:`SubjectIdCollisionError` if any subject id appears twice.

    The id is both the output subdirectory name and the results-CSV row key, so
    a duplicate is unrecoverable data loss rather than cosmetic confusion. This
    is deliberately *not* auto-repaired by widening the id depth: doing so would
    make output folder names a function of cohort composition, so adding one
    subject could rename the output of subjects already processed -- breaking
    re-runs and breaking ``reanalyze`` against an existing output directory.

    The message names the colliding id and the DWI files behind it, and suggests
    the remedy (a deeper id), because the common cause is a BIDS glob where
    every leaf folder is named ``dwi``. It names the remedy in both front ends'
    terms: this is raised from ``BatchRunner.run_batch``, so a GUI user reads it
    too and would otherwise go hunting for a flag they cannot type.
    """
    by_id: dict[str, list[SubjectFiles]] = {}
    for subject in subjects:
        by_id.setdefault(subject.subject_id, []).append(subject)

    collisions = {sid: runs for sid, runs in by_id.items() if len(runs) > 1}
    if not collisions:
        return

    lines = [
        f"{len(collisions)} subject id(s) are used by more than one run. "
        "Each id names an output directory and a results-CSV row, so processing "
        "would overwrite one subject's results with another's."
    ]
    for sid, runs in sorted(collisions.items()):
        lines.append(f"  '{sid}':")
        for run in runs:
            lines.append(f"    {run.dwi_path}")
    lines.append(
        "Increase the id depth so more of the path contributes to the id "
        "(--id-depth on the command line, the 'ID depth' control beside the "
        "subject list in the GUI): depth 3 turns sub-01/ses-1/dwi into "
        "sub-01_ses-1_dwi."
    )
    raise SubjectIdCollisionError("\n".join(lines))


class MissingReversePeError(Exception):
    """
    The ``pair`` RPE scheme is selected but some runs have no reverse-PE image.

    Raised before any data is touched: without the image ``dwifslpreproc``
    rejects its arguments, but only after denoising and Gibbs removal have run,
    which on a large series is the better part of an hour wasted per subject.

    Raised by :func:`check_reverse_pe_available`, which both front ends reach
    through ``BatchRunner.run_batch``.
    """


def subjects_missing_reverse_pe(
    subjects: list["SubjectFiles"], rpe_scheme: str, use_synb0: bool = False
) -> list["SubjectFiles"]:
    """
    The runs that cannot be preprocessed because they lack a reverse-PE image.

    Only the ``pair`` scheme consumes one, and only on the standard route: with
    synB0-DISCO the distortion field comes from the synB0 outputs and the RPE
    scheme is never read. Everywhere else the answer is the empty list.
    """
    if rpe_scheme != "pair" or use_synb0:
        return []
    return [s for s in subjects if not s.reverse_pe_path]


def check_reverse_pe_available(
    subjects: list["SubjectFiles"], rpe_scheme: str, use_synb0: bool = False
) -> None:
    """
    Raise :class:`MissingReversePeError` if any run lacks a needed reverse-PE image.

    See :func:`subjects_missing_reverse_pe` for when one is needed. The message
    names the runs and the remedies in both front ends' terms, since a GUI user
    reads it too.
    """
    missing = subjects_missing_reverse_pe(subjects, rpe_scheme, use_synb0)
    if not missing:
        return

    shown = [f"  {s.subject_id}  ({s.dwi_path})" for s in missing[:10]]
    if len(missing) > 10:
        shown.append(f"  ... and {len(missing) - 10} more")
    lines = [
        f"The RPE scheme is 'pair', but {len(missing)} subject(s) have no reverse "
        "phase-encoding image:",
        *shown,
        "Put the reverse-PE b=0 image in the subject's folder under a name discovery "
        "recognises (e.g. *_PA.nii.gz, *b0_pair*, *RPE*), pass it with --rpe for a "
        "single --dwi subject, or choose the 'none' RPE scheme to run without "
        "susceptibility distortion correction.",
    ]
    raise MissingReversePeError("\n".join(lines))


@dataclass
class SubjectFiles:
    """
    Discovered files for a single subject.

    Attributes
    ----------
    folder_path : str
        Path to the subject's data folder
    subject_id : str
        Subject identifier, and the name of this subject's output directory. At
        the default id depth: the folder basename for single-run folders (e.g.
        "10_1003"), the DWI filename stem for multi-run folders (e.g.
        "DTI64_b1300") to differentiate runs within the same folder. Deeper ids
        prepend more of the path -- see :meth:`SubjectDiscovery.discover_files`.
    dwi_path : str or None
        Path to 4D diffusion-weighted image
    bvec_path : str or None
        Path to gradient directions file
    bval_path : str or None
        Path to b-values file
    json_sidecar_path : str or None
        Path to BIDS JSON sidecar (optional)
    reverse_pe_path : str or None
        Path to reverse phase encoding image (optional)
    fitted_inputs : dict
        The subject's fitted inputs in an ROI-only run: role -> resolved path
        (``fitted_maps.ROLES``). Empty on the raw start point.
    """

    folder_path: str
    subject_id: str
    dwi_path: str | None = None
    bvec_path: str | None = None
    bval_path: str | None = None
    json_sidecar_path: str | None = None
    reverse_pe_path: str | None = None
    fitted_inputs: dict[str, str] = field(default_factory=dict)
    validation_errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Check if all required files are present."""
        return bool(self.dwi_path and self.bvec_path and self.bval_path)

    def get_files_summary(self) -> str:
        """Get a human-readable summary of discovered files."""
        parts = []
        if self.dwi_path:
            parts.append("Diffusion image")
        if self.bvec_path:
            parts.append("bvec")
        if self.bval_path:
            parts.append("bval")
        if self.json_sidecar_path:
            parts.append("JSON")
        if self.reverse_pe_path:
            parts.append("RPE")

        if not parts:
            return "No files found"
        return " + ".join(parts)

    def get_missing_files(self) -> list[str]:
        """Get list of missing required files."""
        missing = []
        if not self.dwi_path:
            missing.append("diffusion image")
        if not self.bvec_path:
            missing.append("bvec file")
        if not self.bval_path:
            missing.append("bval file")
        return missing


class SubjectDiscovery:
    """
    Discover and validate files within a subject folder.

    This class handles automatic file discovery using common naming patterns
    for neuroimaging data (BIDS and non-BIDS formats). Each DWI file with
    matching bvec/bval files is returned as a separate SubjectFiles entry,
    except a b=0-only series, which is a reverse phase-encoding reference
    rather than a subject (see :func:`is_b0_only`).
    """

    # Supported file extensions
    DWI_EXTENSIONS = ["*.nii.gz", "*.nii"]
    BVEC_EXTENSIONS = ["*.bvec", "*.bvecs"]
    BVAL_EXTENSIONS = ["*.bval", "*.bvals"]
    JSON_EXTENSIONS = ["*.json"]

    def __init__(self, folder_path: str, id_depth: int = DEFAULT_ID_DEPTH):
        """
        Initialize discovery for a folder.

        Parameters
        ----------
        folder_path : str
            Path to the subject's data folder
        id_depth : int
            How many trailing path components contribute to the subject id.
            ``1`` (the default) reproduces the historical naming exactly; see
            :meth:`discover_files` for how it composes with the multi-run rule.
        """
        self.folder_path = os.path.abspath(folder_path)
        self.id_depth = max(1, id_depth)

    def discover_files(self) -> list[SubjectFiles]:
        """
        Auto-discover all DWI runs in the folder.

        Each DWI file with matching bvec/bval files becomes a separate entry,
        unless its b-values show no diffusion weighting: a b=0-only series is
        left out of the runs and stays available as a reverse phase-encoding
        image for the runs beside it.

        Naming is delegated to :func:`assign_subject_ids`, which owns the rule
        for both discovery and later re-naming. Ids are built from ``id_depth``
        components of identity, where the *deepest* component is the folder name
        when the folder holds one run and the DWI filename stem when it holds
        several. For ``/data/raw/10_1003``:

        ===== ===================== ================================
        depth 1 run                 2 runs
        ===== ===================== ================================
          1   ``10_1003``           ``DTI64_b1300``
          2   ``raw_10_1003``       ``10_1003_DTI64_b1300``
          3   ``data_raw_10_1003``  ``raw_10_1003_DTI64_b1300``
        ===== ===================== ================================

        At the default depth of 1 this is the historical naming byte for byte.
        Deeper values are what make a BIDS tree addressable: every leaf there is
        named ``dwi``, so ``--id-depth 3`` yields ``sub-01_ses-1_dwi``.

        Ids are *not* auto-disambiguated on collision -- see
        :func:`check_unique_subject_ids` for why widening silently would be worse
        than failing.

        Returns
        -------
        list[SubjectFiles]
            List of discovered file sets, one per DWI run with matching gradients.
            Returns empty list if no valid DWI runs are found.
        """
        # Find all files of each type
        dwi_files = self._find_files(self.DWI_EXTENSIONS)
        bvec_files = self._find_files(self.BVEC_EXTENSIONS)
        bval_files = self._find_files(self.BVAL_EXTENSIONS)
        json_files = self._find_files(self.JSON_EXTENSIONS)

        if not dwi_files:
            return []

        # Build lookup dictionaries by stem for fast matching
        bvec_by_stem = {dwi_stem(f): f for f in bvec_files}
        bval_by_stem = {dwi_stem(f): f for f in bval_files}
        json_by_stem = {dwi_stem(f): f for f in json_files}

        # Find all DWI files with matching bvec/bval
        results: list[SubjectFiles] = []
        matched_dwi_files: list[str] = []

        for dwi_path in dwi_files:
            stem = dwi_stem(dwi_path)

            bvec_match = bvec_by_stem.get(stem)
            bval_match = bval_by_stem.get(stem)
            json_match = json_by_stem.get(stem)

            # Only include if we have matching bvec and bval, and the series
            # carries diffusion weighting (a b0-only series is not a subject)
            if bvec_match and bval_match and not is_b0_only(bval_match):
                subject = SubjectFiles(
                    folder_path=self.folder_path,
                    subject_id=stem,
                    dwi_path=dwi_path,
                    bvec_path=bvec_match,
                    bval_path=bval_match,
                    json_sidecar_path=json_match,
                )
                results.append(subject)
                matched_dwi_files.append(dwi_path)

        assign_subject_ids(results, self.id_depth)

        # Look for reverse PE images for each result
        for subject in results:
            subject.reverse_pe_path = self._find_reverse_pe(matched_dwi_files, subject.dwi_path)

        return results

    def _find_files(self, extensions: list[str]) -> list[str]:
        """Find all files matching given extensions in the folder."""
        files = []
        for ext in extensions:
            pattern = os.path.join(self.folder_path, ext)
            files.extend(glob(pattern))
        return sorted(files)

    def _find_reverse_pe(self, all_dwi_files: list[str], current_dwi: str | None) -> str | None:
        """
        Look for the reverse phase encoding image belonging to ``current_dwi``.

        Two rules, most specific first:

        1. **BIDS partner** -- the file named like ``current_dwi`` but with the
           opposite ``dir-`` entity (``..._dir-AP_dwi`` -> ``..._dir-PA_dwi``).
           This names one specific file, so it wins over any pattern.
        2. **Common patterns** -- a stem ending ``_PA``/``_AP``/``_RL``/``_LR``, or
           containing ``b0_pair``, ``b0_all``, ``RPE``, ``rpe`` or ``reverse``.
           First match wins.

        A file already listed as a run is never returned: two full series with
        opposite phase encoding are two runs, not a run and its reference.

        Parameters
        ----------
        all_dwi_files : list[str]
            All matched DWI files (to exclude from RPE search)
        current_dwi : str or None
            The current subject's DWI file (to exclude)
        """
        partner_stem = bids_reverse_pe_stem(dwi_stem(current_dwi)) if current_dwi else None
        if partner_stem is not None:
            for candidate in self._find_files(self.DWI_EXTENSIONS):
                if dwi_stem(candidate) == partner_stem and candidate not in all_dwi_files:
                    return candidate

        # Common reverse PE naming, matched against the filename stem
        rpe_patterns = [
            "*_PA",
            "*_AP",
            "*_RL",
            "*_LR",
            "*b0_pair*",
            "*b0_all*",
            "*RPE*",
            "*rpe*",
            "*reverse*",
        ]

        candidates = [
            f
            for f in self._find_files(self.DWI_EXTENSIONS)
            if f not in all_dwi_files and f != current_dwi
        ]
        for pattern in rpe_patterns:
            for candidate in candidates:
                if fnmatchcase(dwi_stem(candidate), pattern):
                    return candidate

        return None


def discover_with_subdir_fallback(
    folder: str, id_depth: int = DEFAULT_ID_DEPTH
) -> list[SubjectFiles]:
    """
    Discover DWI runs in a folder, falling back to immediate subdirectories.

    Runs :meth:`SubjectDiscovery.discover_files` on ``folder``. If that finds
    nothing, each immediate subdirectory is scanned in sorted order and the
    results are concatenated. This lets a user select either a single subject
    folder or a parent folder containing several subject folders.

    The fallback is deliberately one level deep only. Deeper trees are reached
    by shell globbing on the CLI (``--subjects /bids/sub-*/ses-1/dwi``) rather
    than by a recursive walk here: shell expansion is more expressive than any
    ``--depth`` flag, and a recursive walk would be CLI-only behaviour, so GUI
    and CLI discovery would diverge.

    Parameters
    ----------
    folder : str
        Folder to scan (a subject folder or a parent of subject folders).
    id_depth : int
        Forwarded to :class:`SubjectDiscovery`; how many trailing path
        components contribute to each subject id.

    Returns
    -------
    list[SubjectFiles]
        Discovered runs. The subdirectory fallback fires only when the
        top-level scan is empty; an empty list means nothing was found at
        either level.
    """
    discovered = SubjectDiscovery(folder, id_depth).discover_files()
    if discovered:
        return discovered

    runs: list[SubjectFiles] = []
    subdirs = sorted(p for p in Path(folder).iterdir() if p.is_dir())
    for subdir in subdirs:
        runs.extend(SubjectDiscovery(str(subdir), id_depth).discover_files())
    return runs


def new_unique_runs(
    existing: list[SubjectFiles], discovered: list[SubjectFiles]
) -> list[SubjectFiles]:
    """
    Filter discovered runs down to those not already present, deduped by DWI path.

    A discovered run is dropped when its ``dwi_path`` matches that of an entry in
    ``existing`` or of an earlier run in ``discovered`` (so duplicates within the
    same scan are also collapsed). Order of the surviving runs is preserved.

    Parameters
    ----------
    existing : list[SubjectFiles]
        Runs already in the session list.
    discovered : list[SubjectFiles]
        Newly discovered runs to filter.

    Returns
    -------
    list[SubjectFiles]
        The subset of ``discovered`` whose DWI paths are new.
    """
    seen = {s.dwi_path for s in existing}
    unique: list[SubjectFiles] = []
    for run in discovered:
        if run.dwi_path in seen:
            continue
        seen.add(run.dwi_path)
        unique.append(run)
    return unique


def parse_json_sidecar(json_path: str) -> dict:
    """
    Parse BIDS JSON sidecar and return its contents.

    Parameters
    ----------
    json_path : str
        Path to JSON sidecar file

    Returns
    -------
    dict
        Parsed JSON contents, or empty dict if parsing fails
    """
    try:
        with open(json_path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def extract_readout_time(json_data: dict, nifti_path: str | None = None) -> float | None:
    """
    Extract total readout time from JSON sidecar data.

    Supports multiple BIDS fields:
    - TotalReadoutTime: Direct value in seconds
    - EffectiveEchoSpacing + ReconMatrixPE: Calculated as EES * (ReconMatrixPE - 1)
    - EffectiveEchoSpacing + PhaseEncodingSteps: Calculated as EES * (PES - 1)
    - EffectiveEchoSpacing + NIfTI dimensions: Uses image matrix size along PE axis

    Parameters
    ----------
    json_data : dict
        Parsed JSON sidecar contents
    nifti_path : str, optional
        Path to corresponding NIfTI file (used to get matrix dimensions if needed)

    Returns
    -------
    float or None
        Total readout time in seconds, or None if not determinable
    """
    # Try direct TotalReadoutTime field
    if "TotalReadoutTime" in json_data:
        try:
            return float(json_data["TotalReadoutTime"])
        except (TypeError, ValueError):
            pass

    # Try calculating from EffectiveEchoSpacing
    ees = json_data.get("EffectiveEchoSpacing")
    if ees is not None:
        try:
            ees = float(ees)

            # Try ReconMatrixPE first
            recon_pe = json_data.get("ReconMatrixPE")
            if recon_pe is not None:
                return ees * (int(recon_pe) - 1)

            # Try PhaseEncodingSteps
            pe_steps = json_data.get("PhaseEncodingSteps")
            if pe_steps is not None:
                return ees * (int(pe_steps) - 1)

            # Try AcquisitionMatrixPE
            acq_pe = json_data.get("AcquisitionMatrixPE")
            if acq_pe is not None:
                return ees * (int(acq_pe) - 1)

            # Fall back to calculating from NIfTI dimensions
            if nifti_path is not None:
                pe_matrix_size = _get_pe_matrix_size_from_nifti(json_data, nifti_path)
                if pe_matrix_size is not None:
                    return ees * (pe_matrix_size - 1)

        except (TypeError, ValueError):
            pass

    return None


def _get_pe_matrix_size_from_nifti(json_data: dict, nifti_path: str) -> int | None:
    """
    Get the matrix size along the phase encoding direction from NIfTI file.

    Parameters
    ----------
    json_data : dict
        JSON sidecar data (to determine PE direction axis)
    nifti_path : str
        Path to NIfTI file

    Returns
    -------
    int or None
        Matrix size along PE axis, or None if cannot be determined
    """
    try:
        import nibabel as nib

        pe_dir = json_data.get("PhaseEncodingDirection", "")

        # Determine which axis is the PE axis
        # i/i- = axis 0, j/j- = axis 1, k/k- = axis 2
        if pe_dir.startswith("i"):
            pe_axis = 0
        elif pe_dir.startswith("j"):
            pe_axis = 1
        elif pe_dir.startswith("k"):
            pe_axis = 2
        else:
            # Default to axis 1 (j) which is most common for axial acquisitions
            pe_axis = 1

        img = nib.load(nifti_path)
        shape = img.shape
        if len(shape) >= 3:
            return shape[pe_axis]

    except Exception:
        pass

    return None


def extract_phase_encoding_direction(json_data: dict) -> str | None:
    """
    Extract phase encoding direction from JSON sidecar data.

    Parameters
    ----------
    json_data : dict
        Parsed JSON sidecar contents

    Returns
    -------
    str or None
        Phase encoding direction (AP, PA, LR, RL, SI, IS), or None if not found
    """
    # BIDS PhaseEncodingDirection field uses i, j, k notation
    # i = left-right, j = anterior-posterior, k = superior-inferior
    # Positive direction is i, j, k; negative is i-, j-, k-
    pe_dir = json_data.get("PhaseEncodingDirection")

    if pe_dir is None:
        return None

    # Map BIDS notation to common notation
    mapping = {
        "i": "LR",
        "i-": "RL",
        "j": "PA",
        "j-": "AP",
        "k": "SI",
        "k-": "IS",
    }

    return mapping.get(pe_dir)
