"""
The golden run: an ROI-only run over the reference subject, against a golden.

The reference subject is THP0001 of OpenNeuro ds000206: its fitted maps and the
inverse warp of an earlier full run (``tests/reference_data/``). The run goes
through the CLI's ``run`` verb in-process with the real tools; only ``applywarp``
executes, because the warp is reused. What it leaves on disk is parsed and
compared with ``tests/goldens/thp0001.json``: ROI centroids and voxel counts
exactly, ALPS values to a relative tolerance of 1e-6. It answers one question:
did the placement or the numbers change?

Opt-in, because it needs FSL and fetches the reference data::

    pytest -m integration tests/test_golden_run.py

A golden changed on purpose is rewritten, inside an environment built from
``tests/tool-environment.yml`` and nowhere else, with ``--update-goldens``.
"""

import json
import os
import tarfile
from pathlib import Path

import pytest

from dti_alps.cli.main import EXIT_OK
from tests import golden_run
from tests.conftest import UPDATE_GOLDENS
from tests.golden_run import SUBJECT
from tests.reference_data import THP0001_FITTED_MAPS, fetch

pytestmark = pytest.mark.integration

GOLDEN = Path(__file__).parent / "goldens" / "thp0001.json"
TOOL_ENVIRONMENT = Path(__file__).parent / "tool-environment.yml"


@pytest.fixture(scope="module")
def outcome(tmp_path_factory):
    """What the golden run left on disk, over a fresh copy of the reference subject."""
    root = tmp_path_factory.mktemp("golden_run")
    with tarfile.open(fetch(THP0001_FITTED_MAPS)) as archive:
        archive.extractall(root / "fitted", filter="data")
    output = root / "out"

    assert golden_run.run(root / "fitted" / SUBJECT, output) == EXIT_OK
    return golden_run.read_outcome(output, SUBJECT)


def test_the_run_places_every_roi_and_writes_every_results_file(outcome):
    assert sorted(outcome["rois"]) == [
        "rois",
        "rois_adaptive",
        "rois_square6",
        "rois_square6_adaptive",
    ]
    assert sorted(outcome["alps"]) == [
        "alps_results.csv",
        "alps_results_rois_adaptive.csv",
        "alps_results_square6.csv",
        "alps_results_square6_adaptive.csv",
    ]


def test_roi_positions_and_alps_values_match_the_golden(outcome, request):
    if request.config.getoption(UPDATE_GOLDENS):
        unmet = golden_run.unmet_pins(TOOL_ENVIRONMENT, os.environ.get("FSLDIR"))
        if unmet:
            pytest.fail(
                "A golden is generated only inside an environment built from "
                f"{TOOL_ENVIRONMENT.name}; FSLDIR={os.environ.get('FSLDIR')} lacks "
                + ", ".join(unmet),
                pytrace=False,
            )
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(outcome, indent=2) + "\n")
        return

    assert GOLDEN.is_file(), (
        f"No golden at {GOLDEN}; generate it with {UPDATE_GOLDENS} "
        f"inside the environment of {TOOL_ENVIRONMENT.name}"
    )
    differing = golden_run.differences(outcome, json.loads(GOLDEN.read_text()))
    assert not differing, "The golden run differs from the golden:\n" + "\n".join(differing)
