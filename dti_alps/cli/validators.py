"""
Argparse ``type=`` validators shared across the CLI verbs.

The ROI and ALPS flags are spelled identically on ``run`` and ``reanalyze`` so a
researcher only learns one vocabulary; that promise is only real if both verbs
validate them the same way. These live here rather than in either verb module so
neither owns the other's rules.

Every bound is read from :mod:`dti_alps.processing.constants` -- the same single
source of truth the GUI spin boxes and the ``AdaptiveSearchConfig`` guard use --
so the three cannot drift apart.
"""

import argparse

from ..processing.constants import (
    ADAPTIVE_SEARCH_RANGE,
    ROI_SPHERE_RADIUS_RANGE,
    ROI_SQUARE_LENGTH_RANGE,
)

# Shape size validation bounds, read from the engine's single source of truth.
SPHERE_RADIUS_MIN, SPHERE_RADIUS_MAX = ROI_SPHERE_RADIUS_RANGE
SQUARE_LENGTH_MIN, SQUARE_LENGTH_MAX = ROI_SQUARE_LENGTH_RANGE

# Adaptive search envelope bounds, from the same single source of truth the GUI
# and the AdaptiveSearchConfig guard use, so the three cannot drift apart.
SEARCH_MIN, SEARCH_MAX = ADAPTIVE_SEARCH_RANGE


def validate_search_value(value: str) -> int:
    """Validate an adaptive-search flag is an int within the allowed range."""
    try:
        parsed = int(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"invalid int value: '{value}'") from err

    if parsed < SEARCH_MIN or parsed > SEARCH_MAX:
        raise argparse.ArgumentTypeError(
            f"must be between {SEARCH_MIN} and {SEARCH_MAX}, got {parsed}"
        )
    return parsed


def _validate_sizes(value: str, noun: str, minimum: float, maximum: float) -> list[float]:
    """Parse comma-separated mm sizes, each within ``minimum``-``maximum`` inclusive."""
    sizes = []
    for part in value.split(","):
        part = part.strip()
        try:
            size = float(part)
        except ValueError as err:
            raise argparse.ArgumentTypeError(f"invalid float value: '{part}'") from err

        # Written as a positive range test so NaN (false in every comparison) fails.
        if not minimum <= size <= maximum:
            raise argparse.ArgumentTypeError(
                f"{noun} must be between {minimum} and {maximum} mm, got {size}"
            )
        sizes.append(size)
    return sizes


def validate_sphere_radii(value: str) -> list[float]:
    """Validate comma-separated sphere radii are within allowed range."""
    return _validate_sizes(value, "radius", SPHERE_RADIUS_MIN, SPHERE_RADIUS_MAX)


def validate_square_lengths(value: str) -> list[float]:
    """Validate comma-separated square side lengths are within allowed range."""
    return _validate_sizes(value, "length", SQUARE_LENGTH_MIN, SQUARE_LENGTH_MAX)
