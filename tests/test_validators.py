"""
Unit tests for the run-readiness validators (``processing/validators.py``) the
GUI and CLI both delegate to. Each test asserts the structured return value,
not a widget effect.
"""

import os

from dti_alps.processing.discovery import SubjectFiles
from dti_alps.processing.validators import (
    is_readout_valid,
    resolve_readout_time,
    validate_runnable,
    validate_synb0_output_dir,
)


def _touch(path: str) -> None:
    """Create an empty file, making parent dirs as needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()


class TestValidateSynb0OutputDir:
    """Tests for validate_synb0_output_dir()."""

    def test_all_present_in_outputs(self, tmp_path):
        """All required files in OUTPUTS itself → ok, empty missing."""
        out = tmp_path / "OUTPUTS"
        out.mkdir()
        _touch(str(out / "topup_fieldcoef.nii.gz"))
        _touch(str(out / "topup_movpar.txt"))
        _touch(str(out / "acqparams.txt"))

        ok, missing = validate_synb0_output_dir(str(out))

        assert ok is True
        assert missing == []

    def test_acqparams_fallback_to_inputs(self, tmp_path):
        """acqparams.txt in sibling ../INPUTS counts as found."""
        out = tmp_path / "OUTPUTS"
        out.mkdir()
        _touch(str(out / "topup_fieldcoef.nii.gz"))
        _touch(str(out / "topup_movpar.txt"))
        _touch(str(tmp_path / "INPUTS" / "acqparams.txt"))

        ok, missing = validate_synb0_output_dir(str(out))

        assert ok is True
        assert missing == []

    def test_all_missing(self, tmp_path):
        """Empty directory → not ok, all three descriptions listed in order."""
        out = tmp_path / "OUTPUTS"
        out.mkdir()

        ok, missing = validate_synb0_output_dir(str(out))

        assert ok is False
        assert missing == [
            "topup_fieldcoef.nii.gz (topup field coefficients)",
            "topup_movpar.txt (topup movement parameters)",
            "acqparams.txt (acquisition parameters)",
        ]

    def test_only_acqparams_missing(self, tmp_path):
        """topup files present but no acqparams anywhere → only acqparams missing."""
        out = tmp_path / "OUTPUTS"
        out.mkdir()
        _touch(str(out / "topup_fieldcoef.nii.gz"))
        _touch(str(out / "topup_movpar.txt"))

        ok, missing = validate_synb0_output_dir(str(out))

        assert ok is False
        assert missing == ["acqparams.txt (acquisition parameters)"]


class TestResolveReadoutTime:
    """Tests for resolve_readout_time()."""

    def test_auto_returns_none(self):
        """auto=True → None regardless of the raw string."""
        assert resolve_readout_time(True, "0.04", 0.05) is None
        assert resolve_readout_time(True, "garbage", 0.05) is None

    def test_valid_string_parsed(self):
        """A parseable raw string is returned as a float."""
        assert resolve_readout_time(False, "0.04", 0.05) == 0.04

    def test_unparseable_falls_back_to_default(self):
        """A non-numeric raw string falls back to the default."""
        assert resolve_readout_time(False, "", 0.05) == 0.05
        assert resolve_readout_time(False, "abc", 0.05) == 0.05

    def test_no_range_rejection(self):
        """Out-of-range values are passed through unchanged (no validation)."""
        # A range-checking validator would reject these; resolve_readout_time must not.
        assert resolve_readout_time(False, "999", 0.05) == 999.0
        assert resolve_readout_time(False, "-1", 0.05) == -1.0
        assert resolve_readout_time(False, "0", 0.05) == 0.0


# A non-empty ROI shapes list; validate_runnable only checks that one exists.
_SHAPES = [{"type": "sphere", "radius": 2.5}]


class TestValidateRunnable:
    """Tests for validate_runnable()."""

    @staticmethod
    def _valid(subject_id: str) -> SubjectFiles:
        return SubjectFiles(
            folder_path="/f",
            subject_id=subject_id,
            dwi_path=f"/{subject_id}.nii.gz",
            bvec_path=f"/{subject_id}.bvec",
            bval_path=f"/{subject_id}.bval",
        )

    @staticmethod
    def _invalid(subject_id: str) -> SubjectFiles:
        # Missing bvec/bval → is_valid is False
        return SubjectFiles(
            folder_path="/f", subject_id=subject_id, dwi_path=f"/{subject_id}.nii.gz"
        )

    def test_runnable(self):
        """Valid subjects + output dir → ok, no kind/payload."""
        assert validate_runnable([self._valid("s1")], "/out", _SHAPES) == (True, None, None)

    def test_no_subjects(self):
        """Empty subject list → no_subjects."""
        assert validate_runnable([], "/out", _SHAPES) == (False, "no_subjects", None)

    def test_invalid_subjects_returns_ids(self):
        """Any invalid subject → invalid_subjects with the invalid ids."""
        subjects = [self._valid("good"), self._invalid("bad1"), self._invalid("bad2")]

        assert validate_runnable(subjects, "/out", _SHAPES) == (
            False,
            "invalid_subjects",
            ["bad1", "bad2"],
        )

    def test_no_output_dir(self):
        """Valid subjects but empty output dir → no_output_dir."""
        assert validate_runnable([self._valid("s1")], "", _SHAPES) == (False, "no_output_dir", None)

    def test_no_roi_shapes(self):
        """An empty ROI shapes list → no_roi_shapes; there is no default fallback."""
        assert validate_runnable([self._valid("s1")], "/out", []) == (
            False,
            "no_roi_shapes",
            None,
        )

    def test_pre_flight_agrees_with_readiness_on_an_empty_shapes_list(self):
        """The Run button and the pre-flight check cannot disagree."""
        from dti_alps.gui.form_model import FormState, compute_readiness

        form = FormState(output_dir="/out", roi_shapes=())
        subjects = [self._valid("s1")]

        ok, _kind, _payload = validate_runnable(subjects, form.output_dir, form.roi_shapes)
        assert ok is compute_readiness(form, subjects).can_run is False

    def test_roi_only_subject_has_no_dwi_and_is_not_invalid(self):
        """Its inputs are the fitted-maps folder, which check_fitted_run answers for."""
        subject = SubjectFiles(folder_path="/fitted/s1", subject_id="s1")

        assert validate_runnable([subject], "/out", _SHAPES, "fitted") == (True, None, None)
        assert validate_runnable([subject], "/out", _SHAPES)[1] == "invalid_subjects"
        assert validate_runnable([], "/out", _SHAPES, "fitted")[1] == "no_subjects"

    def test_first_failure_wins_no_subjects_before_output(self):
        """Empty subjects beats a missing output dir (no_subjects reported first)."""
        assert validate_runnable([], "", _SHAPES) == (False, "no_subjects", None)

    def test_first_failure_wins_invalid_before_output(self):
        """Invalid subjects beat a missing output dir (invalid_subjects first)."""
        ok, kind, payload = validate_runnable([self._invalid("bad")], "", _SHAPES)
        assert (ok, kind, payload) == (False, "invalid_subjects", ["bad"])


class TestReadoutValidityInversionGuard:
    """
    Guard against the Decision-4 inversion: the button check must NOT be the
    coerce-to-default resolver. Auto mode is always valid; unparseable manual
    input is invalid (where resolve_readout_time would return its default).
    """

    def test_auto_mode_always_valid(self):
        assert is_readout_valid(True, "") is True
        assert is_readout_valid(True, "garbage") is True

    def test_manual_unparseable_is_invalid(self):
        assert is_readout_valid(False, "garbage") is False

    def test_manual_parseable_is_valid(self):
        assert is_readout_valid(False, "0.05") is True
