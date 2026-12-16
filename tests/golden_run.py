"""
The golden run's protocol, and what it leaves on disk as plain data.

Shared by the golden run itself (``tests/test_golden_run.py``) and by the
script that derives its reference subject, which must show that masking the
maps changed nothing the golden holds.
"""

import csv
import math
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from dti_alps.cli.main import main
from dti_alps.processing import results_layout

# The reference subject's id: the name of its fitted-maps folder.
SUBJECT = "sub-THP0001"

# One protocol: ROI method Both, the default sphere plus one square, ALPS method Both.
PROTOCOL = (
    "--roi-method", "Both",
    "--sphere", "2.5",
    "--square", "6",
    "--method", "Both",
)  # fmt: skip

ALPS_RELATIVE_TOLERANCE = 1e-6

# A pinned dependency line of a conda environment file: "  - name=version".
_PIN = re.compile(r"^\s*-\s*([A-Za-z0-9_.-]+)=([^=\s]+)\s*$")


def unmet_pins(environment_file: Path, prefix: str | None) -> list[str]:
    """
    The pins of ``environment_file`` that the conda environment at ``prefix`` lacks.

    ``prefix`` is the FSL the engine will run (``FSLDIR``); an environment built
    from the file records each package in ``conda-meta``. A pin is met by that
    version or a patch release of it (``python=3.12`` by 3.12.4), as conda reads
    it. Empty means every pinned package is installed there.
    """
    meta = Path(prefix or "") / "conda-meta"
    unmet = []
    for line in environment_file.read_text().splitlines():
        if not (pin := _PIN.match(line)):
            continue
        name, version = pin.groups()
        records = [*meta.glob(f"{name}-{version}-*.json"), *meta.glob(f"{name}-{version}.*-*.json")]
        if not prefix or not records:
            unmet.append(f"{name}={version}")
    return unmet


def run(fitted_dir: Path, output_dir: Path) -> int:
    """An ROI-only run of the golden protocol, through the CLI's ``run`` verb in-process."""
    return main(
        ["run", "--fitted", str(fitted_dir), "--output", str(output_dir), *PROTOCOL, "--quiet"]
    )


def read_outcome(output_dir: Path, subject_id: str) -> dict:
    """
    What a golden holds, parsed from the results in ``output_dir``.

    ``rois`` maps ROI directory -> ROI name -> the mask's centroid (mean voxel
    index along each axis) and voxel count. ``alps`` maps results CSV -> subject
    -> ALPS column -> value, read as plain CSV so that the engine's own reader
    is among the things the golden checks. Every ROI directory and results CSV present is
    read, so one that appears or disappears shows as a difference.
    """
    subject_dir = output_dir / subject_id
    rois: dict[str, dict] = {}
    for roi_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
        if results_layout.parse_roi_dir(roi_dir.name) is None:
            continue
        rois[roi_dir.name] = {}
        for roi_name in results_layout.ROI_NAMES:
            mask = nib.load(roi_dir / results_layout.roi_mask_name(subject_id, roi_name))
            voxels = np.argwhere(np.asanyarray(mask.dataobj) > 0)
            rois[roi_dir.name][roi_name] = {
                "centroid": [float(x) for x in voxels.mean(axis=0)],
                "voxels": len(voxels),
            }

    alps: dict[str, dict] = {}
    for csv_path in sorted(output_dir.glob("alps_results*.csv")):
        with open(csv_path, newline="") as stream:
            alps[csv_path.name] = {
                row[results_layout.COL_FILENAME]: {
                    # An empty cell is a value the run did not produce.
                    column: float(value) if value else None
                    for column, value in row.items()
                    if "ALPS" in column
                }
                for row in csv.DictReader(stream)
            }
    return {"rois": rois, "alps": alps}


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=ALPS_RELATIVE_TOLERANCE)


def _flat(nested: dict, prefix: str = "") -> dict:
    flat: dict = {}
    for key, value in nested.items():
        name = f"{prefix} / {key}" if prefix else key
        flat.update(_flat(value, name) if isinstance(value, dict) else {name: value})
    return flat


def differences(found: dict, golden: dict) -> list[str]:
    """
    One line per way ``found`` differs from ``golden``; empty when it does not.

    ROI centroids and voxel counts are compared exactly, ALPS values to a
    relative tolerance of 1e-6.
    """
    lines = []
    for section, same in (
        ("rois", lambda a, b: a == b),
        ("alps", _close),
    ):
        ours, theirs = _flat(found[section]), _flat(golden[section])
        for name in sorted(ours.keys() | theirs.keys()):
            if name not in theirs:
                lines.append(f"{section} / {name}: not in the golden")
            elif name not in ours:
                lines.append(f"{section} / {name}: in the golden, missing from the run")
            elif not same(ours[name], theirs[name]):
                lines.append(f"{section} / {name}: {ours[name]} (golden: {theirs[name]})")
    return lines
