"""
Unit tests for the Qt-free shape preview model (gui/shape_preview_model.py).

These call ``build_shape_preview`` with plain values and assert the plain data
it returns -- no PySide6 object is named and no widget is instantiated,
mirroring ``test_form_model.py`` and ``test_viewer_model.py``. That the module
itself imports no toolkit is pinned in ``test_engine_independence.py``.
"""

import pytest

from dti_alps.gui.shape_preview_model import (
    DEFAULT_PREVIEW_VOXEL_SIZE,
    PREVIEW_VOXEL_SIZE_RANGE,
    PREVIEW_VOXEL_SIZE_STEP,
    build_shape_preview,
)
from dti_alps.processing.roi_placement import create_shape_mask


def _preview(kind="sphere", size_mm=2.5, voxel_size_mm=2.0, y_drift=1, z_drift=1, method="Both"):
    return build_shape_preview(
        kind=kind,
        size_mm=size_mm,
        voxel_size_mm=voxel_size_mm,
        max_y_drift=y_drift,
        max_z_drift=z_drift,
        roi_method=method,
    )


class TestVoxelCounts:
    def test_default_sphere_on_2mm_voxels(self):
        """2.5 mm radius on 2 mm voxels: the centre plus its six face neighbours."""
        preview = _preview("sphere", 2.5, 2.0)

        assert preview.total_voxels == 7
        assert preview.slice_voxels == 5
        assert set(preview.voxels) == {(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)}

    def test_square_on_2mm_voxels_is_a_single_slice_block(self):
        """6.0 mm on 2 mm voxels is the centred 3x3 block; 8.0 mm is 5x5."""
        six = _preview("square", 6.0, 2.0)
        eight = _preview("square", 8.0, 2.0)

        assert six.total_voxels == six.slice_voxels == 9
        assert set(six.voxels) == {(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        assert eight.total_voxels == 25

    def test_voxel_size_changes_how_a_size_lands(self):
        """The same 6.0 mm square is 3x3 on 2 mm voxels and 7x7 on 1 mm voxels."""
        assert _preview("square", 6.0, 1.0).total_voxels == 49
        assert _preview("square", 6.0, 3.0).total_voxels == 9

    @pytest.mark.parametrize(
        ("kind", "size_mm", "voxel_size_mm"),
        [
            ("sphere", 1.0, 3.0),
            ("sphere", 2.5, 2.0),
            ("sphere", 4.5, 1.7),
            ("sphere", 6.0, 1.0),
            ("square", 2.0, 3.0),
            ("square", 7.5, 2.5),
            ("square", 10.0, 1.0),
        ],
    )
    def test_counts_agree_with_the_engine_builder(self, kind, size_mm, voxel_size_mm):
        """An independent, generously sized engine mask holds the same voxels."""
        centre = (20, 20, 20)
        mask = create_shape_mask(kind, (41, 41, 41), centre, size_mm, (voxel_size_mm,) * 3)

        preview = _preview(kind, size_mm, voxel_size_mm)

        assert preview.total_voxels == int(mask.sum())
        assert preview.slice_voxels == int(mask[:, :, 20].sum())
        assert all(mask[20 + dx, 20 + dy, 20] for dx, dy in preview.voxels)


class TestOutline:
    def test_sphere_outline_is_its_radius_and_square_outline_half_its_side(self):
        assert _preview("sphere", 2.5).outline_half_extent_mm == 2.5
        assert _preview("square", 6.0).outline_half_extent_mm == 3.0


class TestDrift:
    @pytest.mark.parametrize("method", ["Adaptive", "Both"])
    def test_ghosts_sit_at_plus_and_minus_the_y_drift_in_mm(self, method):
        preview = _preview(voxel_size_mm=2.0, y_drift=2, method=method)

        assert preview.ghost_offsets_mm == (-4.0, 4.0)

    def test_ghosts_scale_with_the_voxel_size(self):
        assert _preview(voxel_size_mm=1.5, y_drift=2).ghost_offsets_mm == (-3.0, 3.0)
        assert _preview(voxel_size_mm=3.0, y_drift=1).ghost_offsets_mm == (-3.0, 3.0)

    def test_standard_hides_ghosts_and_the_z_drift_caption(self):
        preview = _preview(y_drift=3, z_drift=2, method="Standard")

        assert preview.ghost_offsets_mm == ()
        assert preview.z_drift_caption is None

    @pytest.mark.parametrize("method", ["Adaptive", "Both"])
    def test_z_drift_is_a_caption(self, method):
        assert (
            _preview(z_drift=2, method=method).z_drift_caption
            == "Z drift: ±2 slices, not visible in axial view"
        )
        assert (
            _preview(z_drift=1, method=method).z_drift_caption
            == "Z drift: ±1 slice, not visible in axial view"
        )

    def test_view_grows_to_keep_the_furthest_ghost_visible(self):
        """A 6 mm sphere drifting 4 voxels of 3 mm reaches 18 mm from centre."""
        assert _preview("sphere", 6.0, 3.0, y_drift=4).view_half_height_mm > 18.0


class TestCaptions:
    def test_sphere_caption_gives_total_and_in_slice_counts(self):
        assert _preview("sphere", 2.5, 2.0).count_caption == "7 voxels (5 in this slice)"

    def test_square_caption_gives_one_count(self):
        assert _preview("square", 6.0, 2.0).count_caption == "9 voxels"
        assert _preview("square", 2.0, 2.0).count_caption == "1 voxel"

    def test_fixed_notes(self):
        preview = _preview()

        assert preview.snap_hint == "sizes are snapped to whole voxels"
        assert preview.schematic_note == "schematic, not subject anatomy"


class TestSchematic:
    def test_bands_are_10mm_wide_with_centres_12mm_apart(self):
        projection, association = _preview().bands

        assert (projection.name, association.name) == ("Projection", "Association")
        assert projection.centre_x_mm < association.centre_x_mm
        assert association.centre_x_mm - projection.centre_x_mm == 12.0
        assert projection.width_mm == association.width_mm == 10.0

    def test_preview_voxel_size_is_1_to_3mm_defaulting_to_2(self):
        assert PREVIEW_VOXEL_SIZE_RANGE == (1.0, 3.0)
        assert PREVIEW_VOXEL_SIZE_STEP == 0.1
        assert DEFAULT_PREVIEW_VOXEL_SIZE == 2.0
