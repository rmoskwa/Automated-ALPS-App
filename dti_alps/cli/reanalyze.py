"""
The ``reanalyze`` verb: re-run ROI placement + ALPS calculation over an output
directory the pipeline already produced.

Reanalysis reuses each subject's existing tensors and warps, so it changes ROI
geometry, placement method, ALPS method or FA threshold without repeating the
hours of preprocessing that produced them.
"""

import argparse

from ..processing.constants import (
    ALPS_METHODS,
    DEFAULT_ALPS_METHOD,
    DEFAULT_ROI_METHOD,
    FA_THRESHOLD,
    ROI_METHOD_OPTIONS,
    AdaptiveSearchConfig,
)
from ..processing.results_layout import DEFAULT_SPHERE_RADIUS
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

EPILOG = """
Output naming:
  Standard placement: rois_{shape}/ and alps_results_{shape}.csv
  Adaptive placement: rois_{shape}_adaptive/ and alps_results_{shape}_adaptive.csv
  --roi-method Both writes both pairs, one per pass.
  The default 2.5 mm sphere collapses to the bare rois/ and alps_results.csv.
  With no shape flag, the default sphere is reanalyzed.

Examples:
  %(prog)s /path/to/output --sphere 3.0
      Reanalyze with 3mm radius spherical ROIs

  %(prog)s /path/to/output --square 6.0
      Reanalyze with 6mm single-slice square ROIs (3x3 voxels on 2mm data)

  %(prog)s /path/to/output --square 4.5,8
      Reanalyze with 4.5mm and 8mm squares in one run

  %(prog)s /path/to/output --sphere 2.5 --roi-method Adaptive
      Reanalyze with 2.5mm spheres, adaptive placement only

  %(prog)s /path/to/output --sphere 2,3,6
      Reanalyze with 2mm, 3mm, and 6mm spheres in one run

  %(prog)s /path/to/output --sphere 3 --square 6
      Reanalyze with both 3mm sphere and 6mm square ROIs

  %(prog)s /path/to/output --square 6 --roi-method Standard --method ALPS-LAB
      Reanalyze with square ROIs, standard placement, and only ALPS-LAB
"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Wire the ``reanalyze`` flags onto ``parser``."""
    search_defaults = AdaptiveSearchConfig()

    parser.add_argument(
        "output_dir",
        metavar="OUTPUT_DIR",
        help="Path to output directory containing processed subjects",
    )

    # ROI shape options (can be combined)
    parser.add_argument(
        "--sphere",
        type=validate_sphere_radii,
        metavar="RADIUS[,RADIUS,...]",
        help=(
            f"Create spherical ROIs with given radius/radii "
            f"({SPHERE_RADIUS_MIN}-{SPHERE_RADIUS_MAX} mm). "
            f"Comma-separated for multiple (e.g., --sphere 2,3,6). "
            f"With no shape flag, the default {DEFAULT_SPHERE_RADIUS} mm sphere is used."
        ),
    )
    parser.add_argument(
        "--square",
        type=validate_square_lengths,
        metavar="LENGTH[,LENGTH,...]",
        help=(
            f"Create single-slice square ROIs with the specified side length(s) "
            f"({SQUARE_LENGTH_MIN}-{SQUARE_LENGTH_MAX} mm). "
            f"Comma-separated for multiple (e.g., --square 4.5,6)."
        ),
    )

    parser.add_argument(
        "--roi-method",
        choices=ROI_METHOD_OPTIONS,
        default=DEFAULT_ROI_METHOD,
        help=(
            f"ROI placement method; Both runs each pass and writes a CSV per pass "
            f"(default: {DEFAULT_ROI_METHOD}). The run verb takes the same flag."
        ),
    )

    # Adaptive search envelope. Each is validated to the shared 1-4 range and
    # defaults to the historical value; all are inert on the Standard pass,
    # which runs no search.
    search_help_suffix = (
        f"(±voxels, {SEARCH_MIN}-{SEARCH_MAX}; inert unless Adaptive placement runs)"
    )
    parser.add_argument(
        "--search-x",
        type=validate_search_value,
        default=search_defaults.search_x,
        metavar="N",
        help=f"Adaptive search window in X {search_help_suffix}",
    )
    parser.add_argument(
        "--search-y",
        type=validate_search_value,
        default=search_defaults.search_y,
        metavar="N",
        help=f"Adaptive search window in Y {search_help_suffix}",
    )
    parser.add_argument(
        "--search-z",
        type=validate_search_value,
        default=search_defaults.search_z,
        metavar="N",
        help=f"Adaptive search window in Z {search_help_suffix}",
    )
    parser.add_argument(
        "--max-pair-y-offset",
        type=validate_search_value,
        default=search_defaults.max_pair_y_offset,
        metavar="N",
        help=f"Max Y offset between the projection and association ROIs {search_help_suffix}",
    )
    parser.add_argument(
        "--max-pair-z-offset",
        type=validate_search_value,
        default=search_defaults.max_pair_z_offset,
        metavar="N",
        help=f"Max Z offset between the projection and association ROIs {search_help_suffix}",
    )

    parser.add_argument(
        "--method",
        choices=ALPS_METHODS,
        default=DEFAULT_ALPS_METHOD,
        help=f"ALPS calculation method (default: {DEFAULT_ALPS_METHOD})",
    )

    parser.add_argument(
        "--fa-threshold",
        type=float,
        default=FA_THRESHOLD,
        metavar="THRESHOLD",
        help=f"FA threshold for filtering CSF voxels (default: {FA_THRESHOLD})",
    )


def execute(args: argparse.Namespace) -> int:
    """Run reanalysis for every ROI shape named on the command line."""
    from ..processing.reanalysis import ROIShape, run_reanalysis

    # Assemble the envelope from the (validated, defaulted) flags. The 1-4 guard
    # already fired during parse; this construction cannot raise. Inert unless
    # an Adaptive pass runs.
    search = AdaptiveSearchConfig(
        search_x=args.search_x,
        search_y=args.search_y,
        search_z=args.search_z,
        max_pair_y_offset=args.max_pair_y_offset,
        max_pair_z_offset=args.max_pair_z_offset,
    )

    # Build list of ROI shapes from all specified flags
    roi_shapes: list[ROIShape] = []
    if args.sphere:
        for radius in args.sphere:
            roi_shapes.append(ROIShape(shape_type="sphere", sphere_radius=radius))
    if args.square:
        for length in args.square:
            roi_shapes.append(ROIShape(shape_type="square", length=length))

    # No shape flag: the default sphere, exactly as on ``run``.
    if not roi_shapes:
        roi_shapes.append(ROIShape(shape_type="sphere", sphere_radius=DEFAULT_SPHERE_RADIUS))

    # Run reanalysis for each shape
    for roi_shape in roi_shapes:
        if len(roi_shapes) > 1:
            print(f"\n{'=' * 60}")
            print(f"Reanalysis: {roi_shape.name}")
            print(f"{'=' * 60}\n")

        run_reanalysis(
            output_dir=args.output_dir,
            roi_shape=roi_shape,
            roi_method=args.roi_method,
            alps_method=args.method,
            fa_threshold=args.fa_threshold,
            search=search,
        )

    return 0
