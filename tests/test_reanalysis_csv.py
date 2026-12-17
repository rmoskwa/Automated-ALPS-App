"""
Byte-level characterization of the reanalysis ALPS-results CSV.

Covers ``reanalysis._write_reanalysis_csv``: that each ``ReanalysisResult``
field lands in the right column, and a failed subject gets blank cells and its
error. The format itself is ``results_layout.write_alps_csv``'s, tested there.

Pure: no FSL, no nibabel, no sample volumes -- the writer is a free function
driven over constructed ``ReanalysisResult`` objects.
"""

from dti_alps.processing.reanalysis import ReanalysisResult, _write_reanalysis_csv


def _expected_bytes(header: list[str], rows: list[list[str]]) -> bytes:
    """The exact bytes csv.writer emits: comma-joined, CRLF-terminated."""
    lines = [",".join(header), *(",".join(r) for r in rows)]
    return "".join(line + "\r\n" for line in lines).encode()


_LAB_HEADER = [
    "Filename",
    "Left Hemisphere ALPS-LAB",
    "Right Hemisphere ALPS-LAB",
    "Combined ALPS-LAB",
    "Status",
    "Error",
]
_BOTH_HEADER = [
    "Filename",
    "Left Hemisphere ALPS-LAB",
    "Right Hemisphere ALPS-LAB",
    "Combined ALPS-LAB",
    "Left Hemisphere ALPS-PAS",
    "Right Hemisphere ALPS-PAS",
    "Combined ALPS-PAS",
    "Status",
    "Error",
]


def test_both_bytes(tmp_path):
    results = [
        ReanalysisResult(
            subject_id="sub-03",
            status="completed",
            alps_lab_left=1.1,
            alps_lab_right=1.2,
            alps_lab_bilateral=1.15,
            alps_pas_left=0.9,
            alps_pas_right=0.95,
            alps_pas_bilateral=0.925,
        )
    ]
    path = tmp_path / "alps_results.csv"
    _write_reanalysis_csv(str(path), results, "Both")

    assert path.read_bytes() == _expected_bytes(
        _BOTH_HEADER,
        [
            [
                "sub-03",
                "1.100000",
                "1.200000",
                "1.150000",
                "0.900000",
                "0.950000",
                "0.925000",
                "completed",
                "",
            ]
        ],
    )


def test_failed_subject_blank_cells_and_error_message(tmp_path):
    # None metrics -> blank cells; error_message -> Error column; the bilateral
    # field lands in the Combined column.
    results = [
        ReanalysisResult(
            subject_id="sub-01",
            status="completed",
            alps_lab_left=1.1,
            alps_lab_right=1.2,
            alps_lab_bilateral=1.15,
        ),
        ReanalysisResult(subject_id="sub-bad", status="failed", error_message="boom"),
    ]
    path = tmp_path / "alps_results.csv"
    _write_reanalysis_csv(str(path), results, "ALPS-LAB")

    assert path.read_bytes() == _expected_bytes(
        _LAB_HEADER,
        [
            ["sub-01", "1.100000", "1.200000", "1.150000", "completed", ""],
            ["sub-bad", "", "", "", "failed", "boom"],
        ],
    )
