"""Suite-wide pytest configuration."""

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
