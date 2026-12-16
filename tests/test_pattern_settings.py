"""
The remembered name patterns (PRD 0030 decision 10), through a real ``QSettings``.

Each test opens the store on an ini file of its own, and opens it again to
stand for the next launch. ``QtCore`` alone is imported: no window, no display.
"""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings  # noqa: E402

from dti_alps.gui.pattern_settings import (  # noqa: E402
    load_fitted_patterns,
    save_fitted_patterns,
)
from dti_alps.processing.fitted_maps import DEFAULT_PATTERNS  # noqa: E402


@pytest.fixture
def store(tmp_path):
    """Opens the same settings file afresh on every call, as each launch does."""
    return lambda: QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def test_a_first_launch_starts_from_the_defaults(store):
    assert load_fitted_patterns(store()) == DEFAULT_PATTERNS


def test_custom_patterns_survive_a_restart(store):
    custom = {**DEFAULT_PATTERNS, "FA": "*_fractional.nii.gz", "warp": "reg/[ab]_warp*.nii"}

    save_fitted_patterns(store(), custom)

    assert load_fitted_patterns(store()) == custom


def test_saving_the_defaults_forgets_every_custom_pattern(store):
    save_fitted_patterns(store(), {**DEFAULT_PATTERNS, "FA": "*_fractional.nii.gz"})

    save_fitted_patterns(store(), DEFAULT_PATTERNS)

    assert load_fitted_patterns(store()) == DEFAULT_PATTERNS
    assert store().allKeys() == []
