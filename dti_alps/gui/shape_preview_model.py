"""
Toolkit-free shape preview model — what the ROI Placement tab's preview draws.

:func:`build_shape_preview` takes the editor's draft shape (kind, size), the
preview voxel size, the two association-drift values and the ROI method, and
returns a frozen :class:`ShapePreview` of plain data: the ideal outline, the
voxels the mask includes on the centroid slice, voxel counts, ghost-outline
offsets and captions. The Qt widget (``gui/shape_preview.py``) only paints it.

The mask is built with the engine's own :func:`create_shape_mask` on a small
synthetic grid, so the preview cannot show a voxel the engine would not produce
(PRD 0025, Decision 21). Like ``form_model`` and ``viewer_model`` this module
imports no toolkit — only ``numpy`` and ``processing``.

The fibre schematic constants live here, beside the model, because they are
drawing values and not science: the engine never reads them.
"""

from dataclasses import dataclass

import numpy as np

from ..processing.constants import placement_modes
from ..processing.roi_placement import create_shape_mask

# --- Fibre schematic (PRD 0025, Decision 18) ------------------------------- #
# One hemisphere in axial view: projection band on the left, association band on
# the right. Template ROI centres are 12 mm apart in every definition found; the
# 10 mm width is a judgement (narrower than the JHU atlas labels).
BAND_WIDTH_MM = 10.0
BAND_GAP_MM = 2.0
BAND_CENTRE_SPACING_MM = BAND_WIDTH_MM + BAND_GAP_MM

SCALE_BAR_MM = 5.0

# The schematic always shows at least this much on either side of the band
# centres' midline (X) and of the ROI centres (Y); Y grows when a large shape
# plus its drift ghosts would not fit.
_VIEW_HALF_WIDTH_MM = BAND_CENTRE_SPACING_MM / 2 + BAND_WIDTH_MM / 2 + 3.0
_VIEW_MIN_HALF_HEIGHT_MM = 14.0
_VIEW_MARGIN_MM = 2.0

# --- Preview voxel size (PRD 0025, Decision 19) ---------------------------- #
# One isotropic value, a preview aid only: never persisted, never sent to the
# engine.
PREVIEW_VOXEL_SIZE_RANGE = (1.0, 3.0)
PREVIEW_VOXEL_SIZE_STEP = 0.1
DEFAULT_PREVIEW_VOXEL_SIZE = 2.0

SNAP_HINT = "sizes are snapped to whole voxels"
SCHEMATIC_NOTE = "schematic, not subject anatomy"


@dataclass(frozen=True)
class FibreBand:
    """One fibre band of the schematic: a vertical strip centred at ``centre_x_mm``."""

    name: str  # "Projection" or "Association"
    centre_x_mm: float
    width_mm: float


FIBRE_BANDS: tuple[FibreBand, FibreBand] = (
    FibreBand("Projection", -BAND_CENTRE_SPACING_MM / 2, BAND_WIDTH_MM),
    FibreBand("Association", BAND_CENTRE_SPACING_MM / 2, BAND_WIDTH_MM),
)
ASSOCIATION_BAND = FIBRE_BANDS[1]


@dataclass(frozen=True)
class ShapePreview:
    """
    Everything the preview widget paints, in millimetres and voxel offsets.

    The draft is drawn once per band, centred on a voxel at the band's centre:
    ``voxels`` are ``(dx, dy)`` offsets from that centre voxel, each a
    ``voxel_size_mm`` square, and the ideal outline is a circle of radius
    ``outline_half_extent_mm`` (sphere) or a square of that half side (square)
    about the same point.
    """

    kind: str
    voxel_size_mm: float
    outline_half_extent_mm: float
    # Mask voxels on the centroid slice. For a sphere this is its cross-section.
    voxels: tuple[tuple[int, int], ...]
    total_voxels: int
    slice_voxels: int
    # Y offsets (mm) of the association ROI's dashed ghost outlines: the two
    # extremes of the Y-drift constraint. Empty when the method is Standard.
    ghost_offsets_mm: tuple[float, ...]
    count_caption: str
    # None when the method is Standard: no drift constraint is applied.
    z_drift_caption: str | None
    # The schematic's extent about its centre, sized so shape and ghosts fit.
    view_half_width_mm: float
    view_half_height_mm: float
    bands: tuple[FibreBand, FibreBand] = FIBRE_BANDS
    snap_hint: str = SNAP_HINT
    schematic_note: str = SCHEMATIC_NOTE
    scale_bar_mm: float = SCALE_BAR_MM


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def build_shape_preview(
    kind: str,
    size_mm: float,
    voxel_size_mm: float,
    max_y_drift: int,
    max_z_drift: int,
    roi_method: str,
) -> ShapePreview:
    """
    Build the preview of one draft shape on an isotropic ``voxel_size_mm`` grid.

    ``size_mm`` is the sphere's radius or the square's side length. The drift
    values are the Adaptive search's association-drift constraint in voxels;
    they are shown only when ``roi_method`` runs an adaptive pass.
    """
    # A synthetic grid just big enough to hold the shape around its centre voxel
    # (``size_mm`` bounds the reach from the centre for both kinds).
    reach = int(size_mm / voxel_size_mm) + 1
    side = 2 * reach + 1
    centre = (reach, reach, reach)
    mask = create_shape_mask(
        kind, (side, side, side), centre, size_mm, (voxel_size_mm, voxel_size_mm, voxel_size_mm)
    )
    xs, ys = np.nonzero(mask[:, :, reach])
    voxels = tuple((int(x) - reach, int(y) - reach) for x, y in zip(xs, ys, strict=True))
    total_voxels = int(mask.sum())

    if kind == "sphere":
        half_extent = size_mm
        count_caption = f"{_plural(total_voxels, 'voxel')} ({len(voxels)} in this slice)"
    else:
        half_extent = size_mm / 2
        count_caption = _plural(total_voxels, "voxel")

    ghost_offsets: tuple[float, ...] = ()
    z_drift_caption = None
    if any(placement_modes(roi_method)):
        y_drift_mm = max_y_drift * voxel_size_mm
        ghost_offsets = (-y_drift_mm, y_drift_mm)
        z_drift_caption = f"Z drift: ±{_plural(max_z_drift, 'slice')}, not visible in axial view"

    # Vertical reach: the outline or the voxel blocks, whichever is larger, plus
    # the furthest ghost.
    voxel_reach = (max(abs(dy) for _, dy in voxels) + 0.5) * voxel_size_mm
    y_reach = max(half_extent, voxel_reach) + max(ghost_offsets, default=0.0)

    return ShapePreview(
        kind=kind,
        voxel_size_mm=voxel_size_mm,
        outline_half_extent_mm=half_extent,
        voxels=voxels,
        total_voxels=total_voxels,
        slice_voxels=len(voxels),
        ghost_offsets_mm=ghost_offsets,
        count_caption=count_caption,
        z_drift_caption=z_drift_caption,
        view_half_width_mm=_VIEW_HALF_WIDTH_MM,
        view_half_height_mm=max(_VIEW_MIN_HALF_HEIGHT_MM, y_reach + _VIEW_MARGIN_MM),
    )
