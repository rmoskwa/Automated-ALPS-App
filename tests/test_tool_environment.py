"""
The guard on generating a golden: only inside the pinned tool environment.

``unmet_pins`` compares a conda environment file with what an environment's
``conda-meta`` records as installed. No tool and no real environment is needed.
"""

import pytest

from tests.golden_run import unmet_pins

ENVIRONMENT_FILE = """\
name: tools
channels:
  - conda-forge
dependencies:
  - python=3.12
  - pip
  - fsl-basisfield=2203.1
"""


@pytest.fixture
def environment_file(tmp_path):
    path = tmp_path / "environment.yml"
    path.write_text(ENVIRONMENT_FILE)
    return path


def installed(tmp_path, *records):
    meta = tmp_path / "prefix" / "conda-meta"
    meta.mkdir(parents=True)
    for record in records:
        (meta / f"{record}.json").write_text("{}")
    return str(tmp_path / "prefix")


def test_an_environment_holding_every_pin_has_none_unmet(tmp_path, environment_file):
    prefix = installed(tmp_path, "python-3.12.4-h0_cpython", "fsl-basisfield-2203.1-hb6de94e_7")

    assert unmet_pins(environment_file, prefix) == []


def test_another_version_of_a_pinned_package_is_unmet(tmp_path, environment_file):
    prefix = installed(tmp_path, "python-3.11.8-h0_cpython", "fsl-basisfield-2203.12-hb6de94e_0")

    assert unmet_pins(environment_file, prefix) == ["python=3.12", "fsl-basisfield=2203.1"]


def test_without_an_environment_every_pin_is_unmet(environment_file):
    assert unmet_pins(environment_file, None) == ["python=3.12", "fsl-basisfield=2203.1"]
