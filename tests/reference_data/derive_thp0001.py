"""
Derive the golden run's reference subject from a full run of THP0001.

Input: the subject's results folder from a full ``dti-alps run`` (ALPS method
Both) over sub-THP0001 of OpenNeuro ds000206, which holds the fitted maps, the
inverse warp and the brain mask. Output: ``thp0001-fitted-maps.tar.gz``, a
fitted-maps folder that reuses the warp, with every map zeroed outside a slab
of slices around the ROIs. The grid is unchanged, so the warp stays valid, and the zeros compress
to almost nothing.

The masking must not change what the golden holds. The golden protocol is run
over the full maps and over the masked ones, and the ROI positions and ALPS
values, as the results on disk record them, must be identical; the slab is widened until they are, and the script
fails if it cannot make them so. It needs FSL, as any ROI-only run does::

    python -m tests.reference_data.derive_thp0001 OUT/sub-THP0001 ASSET_DIR

Then put the printed SHA-256 into ``tests/reference_data/__init__.py`` and
publish the archive (see README.md here). Data and citation: README.md.
"""

import argparse
import gzip
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from dti_alps.cli.main import EXIT_OK
from dti_alps.processing import results_layout
from tests import golden_run
from tests.golden_run import SUBJECT
from tests.reference_data import THP0001_FITTED_MAPS, sha256_of

# The fitted maps of an ROI-only run with ALPS method Both.
MAP_SUFFIXES = ("FA", "tensor", "V1", "L2", "L3", "V2", "V3")
# Slices kept beyond the outermost ROI voxel, to start with: room for the
# adaptive search to look where it looked in the full maps.
FIRST_MARGIN = 4


class DerivationError(Exception):
    """The reference subject could not be derived. The message says why."""


def _one(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        raise DerivationError(f"Expected one {pattern} in {folder}, found {len(matches)}")
    return matches[0]


def write_fitted_folder(results: Path, folder: Path, keep: slice | None) -> None:
    """
    Write ``results``' fitted maps and inverse warp to ``folder`` as a fitted-maps folder.

    With ``keep``, each map is zeroed outside those slices (the third axis);
    header, grid and data type are the source's. The warp is copied whole: it
    is what maps the templates onto this grid. So is the brain mask, which the
    run needs to check the tensor's component order, the FA map being unmasked.
    """
    registration = folder / results_layout.REGISTRATION_DIR
    registration.mkdir(parents=True)
    for suffix in MAP_SUFFIXES:
        source = _one(results, f"*_{suffix}.nii.gz")
        target = folder / f"{SUBJECT}_{suffix}.nii.gz"
        if keep is None:
            shutil.copyfile(source, target)
            continue
        image = nib.load(source)
        data = np.asanyarray(image.dataobj)
        masked = np.zeros_like(data)
        masked[:, :, keep] = data[:, :, keep]
        nib.save(nib.Nifti1Image(masked, image.affine, image.header), target)
    source_registration = results / results_layout.REGISTRATION_DIR
    for pattern, name in (
        (results_layout.inverse_warp_glob(), results_layout.inverse_warp_name(SUBJECT)),
        (results_layout.brain_mask_glob(), results_layout.brain_mask_name(SUBJECT)),
    ):
        shutil.copyfile(_one(source_registration, pattern), registration / name)


def golden_outcome(fitted: Path, output: Path) -> dict:
    if golden_run.run(fitted, output) != EXIT_OK:
        raise DerivationError(f"The golden protocol failed over {fitted}; see the log in {output}")
    return golden_run.read_outcome(output, SUBJECT)


def roi_slices(output: Path) -> tuple[int, int]:
    """The first and last slice any placed ROI touches."""
    touched = []
    for roi_dir in (output / SUBJECT).iterdir():
        if roi_dir.is_dir() and results_layout.parse_roi_dir(roi_dir.name) is not None:
            for mask in roi_dir.glob("*.nii.gz"):
                data = np.asanyarray(nib.load(mask).dataobj)
                touched.append(np.nonzero(data.any(axis=(0, 1)))[0])
    slices = np.concatenate(touched)
    return int(slices.min()), int(slices.max())


def write_archive(folder: Path, archive: Path) -> None:
    """Tar ``folder`` under its own name, with nothing of this machine or moment in it."""

    def anonymous(member: tarfile.TarInfo) -> tarfile.TarInfo:
        member.mtime = 0
        member.uid = member.gid = 0
        member.uname = member.gname = ""
        return member

    with open(archive, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as tar:
            for path in sorted([folder, *folder.rglob("*")]):
                tar.add(path, path.relative_to(folder.parent), recursive=False, filter=anonymous)


def derive(results: Path, asset_dir: Path) -> Path:
    """Write the archive into ``asset_dir`` and return its path."""
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        write_fitted_folder(results, work / "full" / SUBJECT, keep=None)
        full = golden_outcome(work / "full" / SUBJECT, work / "full_out")
        first, last = roi_slices(work / "full_out")
        depth = nib.load(work / "full" / SUBJECT / f"{SUBJECT}_FA.nii.gz").shape[2]

        margin = FIRST_MARGIN
        while True:
            keep = slice(max(first - margin, 0), min(last + margin, depth - 1) + 1)
            fitted = work / f"masked_{margin}" / SUBJECT
            write_fitted_folder(results, fitted, keep)
            masked = golden_outcome(fitted, work / f"masked_{margin}_out")
            if masked == full:
                break
            if keep.start == 0 and keep.stop == depth:
                raise DerivationError(
                    "The masked and the full maps give different results even with every "
                    "slice kept:\n" + "\n".join(golden_run.differences(masked, full))
                )
            margin += 1

        print(
            f"Slices {keep.start}-{keep.stop - 1} of {depth} kept (ROIs touch {first}-{last}, "
            f"margin {margin}); masked and full maps give identical ROI positions and ALPS values."
        )
        asset_dir.mkdir(parents=True, exist_ok=True)
        archive = asset_dir / THP0001_FITTED_MAPS.name
        write_archive(fitted, archive)
    return archive


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="sub-THP0001's results folder from a full run")
    parser.add_argument("asset_dir", type=Path, help="where to write the archive")
    args = parser.parse_args(argv)
    try:
        archive = derive(args.results, args.asset_dir)
    except DerivationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{archive}  ({archive.stat().st_size / 1e6:.1f} MB)")
    print(f"sha256: {sha256_of(archive)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
