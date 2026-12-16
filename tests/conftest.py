"""Suite-wide pytest configuration."""

UPDATE_COMMAND_SNAPSHOTS = "--update-command-snapshots"


def pytest_addoption(parser):
    parser.addoption(
        UPDATE_COMMAND_SNAPSHOTS,
        action="store_true",
        default=False,
        help="Rewrite the committed command snapshots (tests/command_snapshots/) "
        "from the commands the engine issues now, instead of comparing against them.",
    )
