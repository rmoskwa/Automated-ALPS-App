"""Suite-wide pytest configuration."""

import pytest

from dti_alps.processing.registration.fsl import FSLRegistration

UPDATE_COMMAND_SNAPSHOTS = "--update-command-snapshots"
UPDATE_GOLDENS = "--update-goldens"


def pytest_addoption(parser):
    parser.addoption(
        UPDATE_COMMAND_SNAPSHOTS,
        action="store_true",
        default=False,
        help="Rewrite the committed command snapshots (tests/command_snapshots/) "
        "from the commands the engine issues now, instead of comparing against them.",
    )
    parser.addoption(
        UPDATE_GOLDENS,
        action="store_true",
        default=False,
        help="Rewrite the committed goldens (tests/goldens/) from what the golden run "
        "produces now, instead of comparing against them. Refused outside an environment "
        "built from tests/tool-environment.yml.",
    )


@pytest.fixture
def fsl_present(monkeypatch, tmp_path):
    """Get ROI placement past its FSL-presence gate without FSL installed."""
    monkeypatch.setattr(FSLRegistration, "_get_fsl_bin_dir", lambda self: tmp_path / "fslbin")


@pytest.fixture
def registration_ready(monkeypatch, tmp_path, fsl_present):
    """Get registration past its tool and template gates without FSL or MRtrix3."""
    monkeypatch.setattr(FSLRegistration, "check_available", lambda self: (True, []))
    monkeypatch.setattr(
        FSLRegistration, "get_template_path", lambda self: tmp_path / "JHU-ICBM-FA-1mm.nii.gz"
    )
