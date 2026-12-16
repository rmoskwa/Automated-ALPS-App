"""
Derive the smoke run's reference subject from sub-01, ses-01 of OpenNeuro ds008695.

Input: the session's ``dwi`` folder as the dataset ships it, holding the AP
series and its single reverse-PE (PA) b=0 volume. Output:
``ds008695-smoke-subject.tar.gz``, a subject folder small enough to run from
raw DWI in minutes: the whole brain resampled to 3 mm on the original
orientation, a few b=0 volumes and a subset of the b=900 shell (the session has
no b=1000), and the reverse-PE b=0 on the same grid. The file names keep their
BIDS ``dir-`` entities, which is how discovery pairs the two.

The result is good for one thing, showing that the stages run. Its values mean
nothing. No external tool is needed::

    python -m tests.reference_data.derive_ds008695 DS008695/sub-01/ses-01/dwi ASSET_DIR

Then put the printed SHA-256 into ``tests/reference_data/__init__.py`` and
publish the archive (see README.md here). Data and citation: README.md.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from tests.reference_data import DS008695_SMOKE_SUBJECT, sha256_of
from tests.reference_data.derive_thp0001 import write_archive

# The folder in the archive, and so the subject's id in a run.
SUBJECT = "sub-01"
SERIES = "sub-01_ses-01_dir-AP_dwi"
REVERSE_PE = "sub-01_ses-01_dir-PA_dwi"

VOXEL_MM = 3.0
SHELL = 900
B0_VOLUMES = 3
SHELL_VOLUMES = 16

# What a run reads from a sidecar. The rest describes the full series.
SIDECAR_FIELDS = ("PhaseEncodingDirection", "TotalReadoutTime")


def spread_subset(directions: np.ndarray, count: int) -> list[int]:
    """
    Indices of ``count`` of the unit ``directions`` (one per row), spread over the sphere.

    Starts from the first and repeatedly adds the direction farthest from those
    already chosen, a direction and its opposite counting as the same.
    """
    chosen = [0]
    while len(chosen) < count:
        nearest = np.abs(directions @ directions[chosen].T).max(axis=1)
        nearest[chosen] = np.inf
        chosen.append(int(nearest.argmin()))
    return sorted(chosen)


def select_volumes(bvals: np.ndarray, bvecs: np.ndarray) -> list[int]:
    """The volumes kept, in acquisition order: b=0s spread over the series, then the shell."""
    b0s = np.flatnonzero(bvals == 0)
    shell = np.flatnonzero(bvals == SHELL)
    kept_b0s = b0s[np.linspace(0, len(b0s) - 1, B0_VOLUMES).round().astype(int)]
    kept_shell = shell[spread_subset(bvecs[:, shell].T, SHELL_VOLUMES)]
    return sorted({*kept_b0s.tolist(), *kept_shell.tolist()})


def resample(image: nib.Nifti1Image, volumes: list[int] | None = None) -> nib.Nifti1Image:
    """
    ``image`` on a grid of ``VOXEL_MM`` voxels covering the same field of view.

    The axes keep their directions, so the gradient table stays valid. Each
    volume is smoothed to the new resolution before it is sampled. ``volumes``
    picks from a series' fourth axis; a single volume is returned as one.
    """
    scale = VOXEL_MM / np.array(image.header.get_zooms()[:3], dtype=float)
    shape = tuple(int(n) for n in np.round(np.array(image.shape[:3]) / scale))
    # Voxel centres: output index i sits at input index (i + 0.5) * scale - 0.5.
    offset = 0.5 * scale - 0.5
    sigma = np.sqrt(np.maximum(scale**2 - 1, 0)) / 2.355

    data = np.asanyarray(image.dataobj)
    series = data.reshape(*data.shape[:3], -1)
    out = np.empty((*shape, len(volumes) if volumes else series.shape[3]), dtype=np.int16)
    for target, source in enumerate(volumes or range(series.shape[3])):
        smooth = ndimage.gaussian_filter(series[..., source].astype(np.float32), sigma)
        sampled = ndimage.affine_transform(
            smooth, np.diag(scale), offset, output_shape=shape, order=1, mode="nearest"
        )
        out[..., target] = np.clip(np.round(sampled), 0, np.iinfo(np.int16).max)

    to_source = np.eye(4)
    to_source[:3, :3] = np.diag(scale)
    to_source[:3, 3] = offset
    resampled = nib.Nifti1Image(out if data.ndim == 4 else out[..., 0], image.affine @ to_source)
    resampled.header.set_xyzt_units("mm", "sec")
    return resampled


def write_sidecar(source: Path, target: Path) -> None:
    fields = json.loads(source.read_text())
    target.write_text(json.dumps({name: fields[name] for name in SIDECAR_FIELDS}, indent=2) + "\n")


def write_subject(dwi_dir: Path, folder: Path) -> None:
    """Write the smoke run's reference subject to ``folder`` from the session's ``dwi`` folder."""
    folder.mkdir(parents=True)
    bvals = np.loadtxt(dwi_dir / f"{SERIES}.bval")
    bvecs = np.loadtxt(dwi_dir / f"{SERIES}.bvec")
    volumes = select_volumes(bvals, bvecs)

    nib.save(resample(nib.load(dwi_dir / f"{SERIES}.nii.gz"), volumes), folder / f"{SERIES}.nii.gz")
    np.savetxt(folder / f"{SERIES}.bval", bvals[volumes][None], fmt="%d")
    np.savetxt(folder / f"{SERIES}.bvec", bvecs[:, volumes], fmt="%.6f")
    write_sidecar(dwi_dir / f"{SERIES}.json", folder / f"{SERIES}.json")

    nib.save(resample(nib.load(dwi_dir / f"{REVERSE_PE}.nii.gz")), folder / f"{REVERSE_PE}.nii.gz")
    (folder / f"{REVERSE_PE}.bval").write_text("0\n")
    (folder / f"{REVERSE_PE}.bvec").write_text("0\n0\n0\n")
    write_sidecar(dwi_dir / f"{REVERSE_PE}.json", folder / f"{REVERSE_PE}.json")


def derive(dwi_dir: Path, asset_dir: Path) -> Path:
    """Write the archive into ``asset_dir`` and return its path."""
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch) / SUBJECT
        write_subject(dwi_dir, folder)
        series = nib.load(folder / f"{SERIES}.nii.gz")
        print(f"{series.shape[:3]} voxels of {VOXEL_MM:g} mm, {series.shape[3]} volumes")
        asset_dir.mkdir(parents=True, exist_ok=True)
        archive = asset_dir / DS008695_SMOKE_SUBJECT.name
        write_archive(folder, archive)
    return archive


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dwi_dir", type=Path, help="ds008695's sub-01/ses-01/dwi folder")
    parser.add_argument("asset_dir", type=Path, help="where to write the archive")
    args = parser.parse_args(argv)
    try:
        archive = derive(args.dwi_dir, args.asset_dir)
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{archive}  ({archive.stat().st_size / 1e6:.1f} MB)")
    print(f"sha256: {sha256_of(archive)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
