"""
The single IO shell that places ROIs in native space for DTI-ALPS.

The *paths in -> mask files on disk* twin of the pure ``roi_placement`` leaf
(*arrays in -> masks/tuples out*). ``place_rois_in_native`` composes the pure
kernels into the one native-placement body both callers share: it transforms the
four ROI templates into native space (cache-if-exists ``applywarp`` via the
injected :class:`ToolRunner`), finds each template centroid, loads V1/L2/L3 only
when adaptive placement needs them (with the V1-missing fallback), jointly
adapts each projection/association pair, creates the masks, and saves them under
``results_layout.roi_mask_name``.

Both ``registration/fsl.py::place_rois`` and ``reanalysis.py::reanalyze_subject``
call this instead of each carrying its own copy of the loop (PRD 0014). This leaf
never imports the ``registration`` result dataclasses -- the dependency arrow
points ``registration -> placement``, never back -- so failure is a raised
:class:`ROIPlacementError` that each caller translates into its own envelope.
"""

import os
from collections.abc import Callable
from pathlib import Path

import nibabel as nib
import numpy as np

from . import results_layout
from .constants import AdaptiveSearchConfig
from .roi_placement import (
    SHAPE_KINDS,
    adaptive_roi_pair_placement,
    calculate_roi_quality,
    create_shape_mask,
    find_mask_centroid,
)
from .tool_runner import ToolRunner


class ROIPlacementError(Exception):
    """Raised on an unknown shape kind, a failed transform, or an empty transformed ROI.

    The neutral failure signal of the placement shell: the shell lives in an
    engine leaf and must not import ``ROIPlacementResult`` from
    ``registration/base.py`` (that would invert the dependency arrow). Each
    caller catches this and builds its own failure envelope.
    """


def place_rois_in_native(
    *,
    runner: ToolRunner,
    applywarp_cmd: str,
    fa_path: str,
    inverse_warp: Path,
    roi_templates: dict[str, Path],
    reg_dir: Path,
    roi_dir: Path,
    prefix: str,
    shape_type: str,
    size_mm: float,
    adaptive: bool,
    search: AdaptiveSearchConfig | None = None,
    v1_path: str | None = None,
    l2_path: str | None = None,
    l3_path: str | None = None,
    log: Callable[[str], None] = lambda _: None,
) -> tuple[dict[str, str], dict[str, tuple[int, int, int]]]:
    """
    Place the four ROIs in native space for one shape and one placement mode.

    Parameters
    ----------
    runner : ToolRunner
        Seam for external command execution (real subprocess or a test fake).
    applywarp_cmd : str
        Resolved ``applywarp`` command. Required -- the caller resolves FSL's
        bin dir; the shell never falls back to ``PATH`` so FSLDIR-only installs
        keep working (PRD 0014 Decision 4).
    fa_path : str
        Native-space FA image; the reference grid, affine, header, and FA data.
    inverse_warp : Path
        JHU->subject inverse warp.
    roi_templates : dict of {roi_name: Path}
        The four template masks to transform (left/right proj/assoc).
    reg_dir : Path
        Where the transformed-template intermediates live (and are cached).
    roi_dir : Path
        Output directory for the ROI masks (caller pre-creates it).
    prefix : str
        Subject identifier; drives the transformed + mask filenames.
    shape_type : str
        The shape kind: "sphere" or "square".
    size_mm : float
        The shape size in mm: the sphere's radius or the square's side length.
    adaptive : bool
        Whether to jointly adapt each projection/association pair.
    search : AdaptiveSearchConfig or None
        The five-integer search envelope for the joint pair search. ``None``
        builds a fresh default (``3 / 1 / 2 / 1 / 1``). Ignored when
        ``adaptive`` is False (Standard placement runs no search).
    v1_path, l2_path, l3_path : str or None
        Eigenvector / eigenvalue paths, loaded only for adaptive placement.
    log : callable
        Sink for progress lines.

    Returns
    -------
    tuple of (roi_mask_paths, roi_centroids)
        The written mask paths and the (possibly adapted) centroids, both keyed
        by ROI name.

    Raises
    ------
    ROIPlacementError
        On an unknown shape kind, a failed template transform, or a transformed
        ROI with no voxels.
    """
    # The search envelope is only consulted for adaptive placement; default it
    # here so callers that never adapt need not build one.
    search = search or AdaptiveSearchConfig()

    # Load reference image for shape, affine/header, FA data, and voxel size.
    ref_img = nib.load(fa_path)
    ref_shape = ref_img.shape[:3]
    fa_data = ref_img.get_fdata()
    voxel_size = ref_img.header.get_zooms()[:3]

    def build_mask(centroid: tuple[int, int, int]) -> np.ndarray:
        return create_shape_mask(shape_type, ref_shape, centroid, size_mm, voxel_size)

    # Reject an unknown kind before any transform runs or mask is written.
    if shape_type not in SHAPE_KINDS:
        raise ROIPlacementError(
            f"Unknown ROI shape kind {shape_type!r}; expected one of {SHAPE_KINDS}"
        )

    log(f"  Shape: {shape_type}, size: {size_mm} mm")

    v1_data = None

    # Load V1 data for fiber orientation analysis (adaptive placement only)
    if adaptive:
        log(
            f"  Adaptive ROI placement enabled "
            f"(±{search.search_x} X, ±{search.search_y} Y, ±{search.search_z} Z voxels)"
        )
        log(
            f"  Pair offset (projection vs association) limited to ±{search.max_pair_y_offset} Y, "
            f"±{search.max_pair_z_offset} Z voxels"
        )
        if v1_path and os.path.exists(v1_path):
            v1_data = nib.load(v1_path).get_fdata()
        else:
            log("  WARNING: V1 data not available")
            log("  Skipping adaptive placement")
            adaptive = False

    # Load L2/L3 data for radial asymmetry penalty in adaptive placement
    l2_data = None
    l3_data = None
    if adaptive:
        if l2_path and os.path.exists(l2_path) and l3_path and os.path.exists(l3_path):
            l2_data = nib.load(l2_path).get_fdata()
            l3_data = nib.load(l3_path).get_fdata()
            log("  L2/L3 data loaded for radial asymmetry penalty")

    roi_centroids: dict[str, tuple[int, int, int]] = {}
    roi_native_paths: dict[str, str] = {}
    template_centroids: dict[str, tuple[int, int, int]] = {}

    # First pass: Transform all ROIs (cache-if-exists) and get template centroids
    for roi_name, roi_template in roi_templates.items():
        roi_transformed = reg_dir / f"{prefix}_{roi_name}_transformed.nii.gz"

        # The transformed templates depend only on (inverse_warp, template, FA
        # reference grid) -- none of which vary by shape or placement mode -- so
        # a previously-produced output is reused (PRD 0014 Decision 5).
        if not roi_transformed.exists():
            log(f"  Transforming {roi_name}...")
            cmd = [
                applywarp_cmd,
                f"--ref={fa_path}",
                f"--in={roi_template}",
                f"--warp={inverse_warp}",
                f"--out={roi_transformed}",
                "--interp=nn",
            ]
            # The runner never raises: a non-zero exit (including a missing
            # binary at 127) is reported as a return code, so failure is mapped
            # to a raised ROIPlacementError here rather than a caught exception.
            transform_result = runner.run(cmd, on_line=log)
            if transform_result.returncode != 0:
                raise ROIPlacementError(f"FSL applywarp failed: {transform_result.output}")
            if not roi_transformed.exists():
                raise ROIPlacementError(f"{roi_name} transformed ROI not created")

        # Load transformed mask and find centroid
        transformed_data = nib.load(str(roi_transformed)).get_fdata()
        centroid = find_mask_centroid(transformed_data)
        if centroid is None:
            raise ROIPlacementError(f"No voxels found in transformed {roi_name}")

        template_centroids[roi_name] = centroid
        log(f"    Template centroid: {centroid}")

    # Second pass: Jointly adapt projection and association ROI pairs
    # This optimizes both ROIs together to find the best combined placement
    # while respecting the Y/Z pair-offset constraint between paired ROIs
    for side in ["left", "right"]:
        proj_name = f"{side}_proj"
        assoc_name = f"{side}_assoc"
        proj_centroid = template_centroids[proj_name]
        assoc_centroid = template_centroids[assoc_name]

        if adaptive and v1_data is not None:
            # Calculate original purities for logging
            orig_proj_mask = build_mask(proj_centroid)
            orig_assoc_mask = build_mask(assoc_centroid)

            orig_proj_purity, _, _, _ = calculate_roi_quality(
                v1_data, fa_data, orig_proj_mask, "proj"
            )
            orig_assoc_purity, _, _, _ = calculate_roi_quality(
                v1_data, fa_data, orig_assoc_mask, "assoc"
            )

            # Jointly adapt both ROIs as a pair
            (
                adaptive_proj,
                adaptive_assoc,
                adaptive_proj_purity,
                adaptive_assoc_purity,
                _,
            ) = adaptive_roi_pair_placement(
                proj_centroid,
                assoc_centroid,
                v1_data,
                fa_data,
                ref_shape,
                voxel_size,
                size_mm=size_mm,
                search_x=search.search_x,
                search_y=search.search_y,
                search_z=search.search_z,
                max_pair_y_offset=search.max_pair_y_offset,
                max_pair_z_offset=search.max_pair_z_offset,
                shape_type=shape_type,
                l2_data=l2_data,
                l3_data=l3_data,
            )

            # Log projection ROI adjustment
            proj_offset = (
                adaptive_proj[0] - proj_centroid[0],
                adaptive_proj[1] - proj_centroid[1],
                adaptive_proj[2] - proj_centroid[2],
            )
            if proj_offset != (0, 0, 0):
                log(f"    {proj_name} adapted: {adaptive_proj} (offset: {proj_offset})")
                log(
                    f"    Purity: {orig_proj_purity * 100:.0f}% -> {adaptive_proj_purity * 100:.0f}%"
                )
            else:
                log(
                    f"    {proj_name} no adjustment needed "
                    f"(purity: {adaptive_proj_purity * 100:.0f}%)"
                )

            # Log association ROI adjustment
            assoc_offset = (
                adaptive_assoc[0] - assoc_centroid[0],
                adaptive_assoc[1] - assoc_centroid[1],
                adaptive_assoc[2] - assoc_centroid[2],
            )
            pair_y_offset = abs(adaptive_assoc[1] - adaptive_proj[1])
            pair_z_offset = abs(adaptive_assoc[2] - adaptive_proj[2])
            if assoc_offset != (0, 0, 0):
                log(f"    {assoc_name} adapted: {adaptive_assoc} (offset: {assoc_offset})")
                log(
                    f"    Purity: {orig_assoc_purity * 100:.0f}% -> "
                    f"{adaptive_assoc_purity * 100:.0f}%"
                )
                log(
                    f"    Pair offset from {proj_name}: Y={pair_y_offset}, Z={pair_z_offset} voxels"
                )
            else:
                log(
                    f"    {assoc_name} no adjustment needed "
                    f"(purity: {adaptive_assoc_purity * 100:.0f}%)"
                )

            proj_centroid = adaptive_proj
            assoc_centroid = adaptive_assoc

        roi_centroids[proj_name] = proj_centroid
        roi_centroids[assoc_name] = assoc_centroid

        # Create and save projection ROI mask
        proj_mask = build_mask(proj_centroid)
        n_voxels = int(np.sum(proj_mask))
        log(f"    Created {proj_name} with {n_voxels} voxels")

        proj_path = roi_dir / results_layout.roi_mask_name(prefix, proj_name)
        proj_img = nib.Nifti1Image(proj_mask.astype(np.float32), ref_img.affine, ref_img.header)
        nib.save(proj_img, str(proj_path))
        roi_native_paths[proj_name] = str(proj_path)

        # Create and save association ROI mask
        assoc_mask = build_mask(assoc_centroid)
        n_voxels = int(np.sum(assoc_mask))
        log(f"    Created {assoc_name} with {n_voxels} voxels")

        assoc_path = roi_dir / results_layout.roi_mask_name(prefix, assoc_name)
        assoc_img = nib.Nifti1Image(assoc_mask.astype(np.float32), ref_img.affine, ref_img.header)
        nib.save(assoc_img, str(assoc_path))
        roi_native_paths[assoc_name] = str(assoc_path)

    log("ROI placement completed successfully")
    log(f"  Left projection ROI: {roi_native_paths['left_proj']}")
    log(f"  Left association ROI: {roi_native_paths['left_assoc']}")
    log(f"  Right projection ROI: {roi_native_paths['right_proj']}")
    log(f"  Right association ROI: {roi_native_paths['right_assoc']}")

    return roi_native_paths, roi_centroids
