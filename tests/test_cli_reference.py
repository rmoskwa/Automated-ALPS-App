"""
The checked-in CLI reference (``docs/cli.md``) must match the parsers.

The reference is generated, never hand-edited, so a flag added, renamed, or
reworded without regenerating it is caught here rather than by a user reading a
stale document.
"""

from pathlib import Path

from dti_alps.cli import reference

CLI_DOC = Path(__file__).parent.parent / "docs" / "cli.md"


def test_checked_in_reference_matches_the_parsers():
    assert CLI_DOC.read_text(encoding="utf-8") == reference.render(), (
        "docs/cli.md is out of date; regenerate it with "
        "`python -m dti_alps.cli.reference > docs/cli.md`"
    )
