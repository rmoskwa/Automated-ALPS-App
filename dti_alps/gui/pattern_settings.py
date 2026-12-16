"""
The remembered name patterns of the fitted inputs (PRD 0030 decision 10).

The only thing the application keeps in ``QSettings`` (the last-used browse
folders are ``user_config``'s). Only name patterns are kept: never a fitted
input's path, the fitted-maps folder or the start point. Which patterns
are worth keeping, and what a launch makes of what was kept, are
``form_model``'s decisions; this module only reads and writes the store.
"""

from collections.abc import Mapping

from PySide6.QtCore import QSettings

from .form_model import custom_fitted_patterns, remembered_fitted_patterns

_GROUP = "fitted_patterns"


def open_settings() -> QSettings:
    """The application's settings store, in the platform's place for one."""
    return QSettings("dti-alps", "dti-alps")


def load_fitted_patterns(settings: QSettings) -> dict[str, str]:
    """Every role's name pattern: the remembered ones over the defaults."""
    settings.beginGroup(_GROUP)
    saved = {role: settings.value(role) for role in settings.childKeys()}
    settings.endGroup()
    return remembered_fitted_patterns(saved)


def save_fitted_patterns(settings: QSettings, patterns: Mapping[str, str]) -> None:
    """Remember ``patterns``, replacing whatever was remembered before."""
    settings.remove(_GROUP)
    for role, pattern in custom_fitted_patterns(patterns).items():
        settings.setValue(f"{_GROUP}/{role}", pattern)
    settings.sync()
