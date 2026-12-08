"""
Tests for the reverse-PE availability guard: the ``pair`` RPE scheme cannot run
without a reverse phase-encoding image, and the batch must say so up front.
"""

import os

import pytest

from dti_alps.processing.batch import BatchRunner
from dti_alps.processing.discovery import (
    MissingReversePeError,
    SubjectDiscovery,
    check_reverse_pe_available,
    subjects_missing_reverse_pe,
)
from dti_alps.processing.state import BatchConfig, BatchState


def _create_empty_file(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()


def _make_dwi_set(folder: str, stem: str) -> None:
    for ext in ("nii.gz", "bvec", "bval"):
        _create_empty_file(os.path.join(folder, f"{stem}.{ext}"))


class TestReversePeGuard:
    """
    The ``pair`` RPE scheme cannot run without a reverse-PE image; saying so up
    front beats dwifslpreproc saying so after denoising has already run.
    """

    def _runs(self, tmp_path, with_rpe: bool):
        folder = str(tmp_path / "subj")
        _make_dwi_set(folder, "dwi")
        if with_rpe:
            _create_empty_file(os.path.join(folder, "sub_b0_pair.nii.gz"))
        return SubjectDiscovery(folder).discover_files()

    def test_pair_scheme_without_an_image_is_rejected(self, tmp_path):
        runs = self._runs(tmp_path, with_rpe=False)

        with pytest.raises(MissingReversePeError) as excinfo:
            check_reverse_pe_available(runs, "pair")

        message = str(excinfo.value)
        assert "subj" in message
        assert "--rpe" in message

    def test_pair_scheme_with_an_image_passes(self, tmp_path):
        check_reverse_pe_available(self._runs(tmp_path, with_rpe=True), "pair")

    @pytest.mark.parametrize("scheme", ["none", "all", "header"])
    def test_other_schemes_need_no_image(self, tmp_path, scheme):
        check_reverse_pe_available(self._runs(tmp_path, with_rpe=False), scheme)

    def test_synb0_route_needs_no_image(self, tmp_path):
        runs = self._runs(tmp_path, with_rpe=False)

        assert subjects_missing_reverse_pe(runs, "pair", use_synb0=True) == []

    def test_long_lists_are_truncated(self, tmp_path):
        runs = self._runs(tmp_path, with_rpe=False) * 14

        with pytest.raises(MissingReversePeError, match="and 4 more"):
            check_reverse_pe_available(runs, "pair")

    def test_run_batch_raises_before_touching_data(self, tmp_path):
        runs = self._runs(tmp_path, with_rpe=False)
        config = BatchConfig(output_dir=str(tmp_path / "out"), rpe_scheme="pair")
        state = BatchState(config=config, subjects=runs)
        messages = []

        with pytest.raises(MissingReversePeError):
            BatchRunner(state, progress_callback=messages.append).run_batch()

        assert messages == []
        assert not (tmp_path / "out").exists()
