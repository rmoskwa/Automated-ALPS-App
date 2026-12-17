"""
The checked-in CLI reference (``docs/cli.md``) must match the parsers.

The reference is generated, never hand-edited, so a flag added, renamed, or
reworded without regenerating it is caught here rather than by a user reading a
stale document.
"""

from pathlib import Path

import pytest

from dti_alps.cli import main as cli_main
from dti_alps.cli import reference

CLI_DOC = Path(__file__).parent.parent / "docs" / "cli.md"


def test_checked_in_reference_matches_the_parsers():
    assert CLI_DOC.read_text(encoding="utf-8") == reference.render(), (
        "docs/cli.md is out of date; regenerate it with "
        "`python -m dti_alps.cli.reference > docs/cli.md`"
    )


def test_help_all_prints_the_reference_and_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli_main.main(["--help-all"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == reference.render()
