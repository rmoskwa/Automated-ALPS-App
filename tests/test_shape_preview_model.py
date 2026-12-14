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
    PREVIEW_VOXEL_SIZE_RANGES,
    PREVIEW_VOXEL_SIZE_STEP,
    build_shape_preview,
)
from dti_alps.processing.roi_placement import create_shape_mask


def _preview(kind="sphere", size_mm=2.5, voxel_size_mm=2.0):
    """``voxel_size_mm`` is an (x, y, z) triple, or one number for an isotropic grid."""
    if isinstance(voxel_size_mm, float | int):
        voxel_size_mm = (float(voxel_size_mm),) * 3
    return build_shape_preview(kind=kind, size_mm=size_mm, voxel_size_mm=voxel_size_mm)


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
            ("sphere", 4.0, (1.8, 2.0, 4.0)),
            ("sphere", 6.0, (1.0, 3.0, 6.0)),
            ("square", 7.5, (2.5, 1.2, 5.0)),
        ],
    )
    def test_counts_agree_with_the_engine_builder(self, kind, size_mm, voxel_size_mm):
        """An independent, generously sized engine mask holds the same voxels."""
        if isinstance(voxel_size_mm, float):
            voxel_size_mm = (voxel_size_mm,) * 3
        centre = (20, 20, 20)
        mask = create_shape_mask(kind, (41, 41, 41), centre, size_mm, voxel_size_mm)

        preview = _preview(kind, size_mm, voxel_size_mm)

        assert preview.total_voxels == int(mask.sum())
        assert preview.slice_voxels == int(mask[:, :, 20].sum())
        assert all(mask[20 + dx, 20 + dy, 20] for dx, dy in preview.voxels)


class TestAnisotropicVoxels:
    def test_thin_slices_raise_a_spheres_total_but_not_its_slice(self):
        """2.5 mm radius on 2x2x1 mm: 5 voxels on each of z=0,+-1 and 1 on z=+-2."""
        preview = _preview("sphere", 2.5, (2.0, 2.0, 1.0))

        assert preview.total_voxels == 17
        assert preview.slice_voxels == 5
        assert preview.count_caption == "17 voxels (5 in this slice)"

    def test_slice_thickness_never_changes_a_square(self):
        """A square stays on its own slice: 6.0 mm on 2x2 in-plane is 3x3 at any Z."""
        for z_mm in (1.0, 2.0, 6.0):
            assert _preview("square", 6.0, (2.0, 2.0, z_mm)).total_voxels == 9

    def test_unequal_in_plane_sides_land_differently_per_axis(self):
        """2.5 mm radius on 1x2 mm in-plane: 5 across X at dy=0, 3 at dy=+-1."""
        preview = _preview("sphere", 2.5, (1.0, 2.0, 2.0))

        assert preview.slice_voxels == 11
        assert max(dx for dx, _ in preview.voxels) == 2
        assert max(dy for _, dy in preview.voxels) == 1
        assert preview.voxel_size_mm == (1.0, 2.0, 2.0)


class TestOutline:
    def test_sphere_outline_is_its_radius_and_square_outline_half_its_side(self):
        assert _preview("sphere", 2.5).outline_half_extent_mm == 2.5
        assert _preview("square", 6.0).outline_half_extent_mm == 3.0


class TestCaptions:
    def test_sphere_caption_gives_total_and_in_slice_counts(self):
        assert _preview("sphere", 2.5, 2.0).count_caption == "7 voxels (5 in this slice)"

    def test_square_caption_gives_one_count(self):
        assert _preview("square", 6.0, 2.0).count_caption == "9 voxels"
        assert _preview("square", 2.0, 2.0).count_caption == "1 voxel"

    def test_snap_hint(self):
        assert _preview().snap_hint == "sizes are snapped to whole voxels"


class TestSchematic:
    def test_bands_are_10mm_wide_with_centres_12mm_apart(self):
        projection, association = _preview().bands

        assert (projection.name, association.name) == ("Projection", "Association")
        assert projection.centre_x_mm < association.centre_x_mm
        assert association.centre_x_mm - projection.centre_x_mm == 12.0
        assert projection.width_mm == association.width_mm == 10.0

    def test_preview_voxel_size_ranges_allow_thick_slices(self):
        """X and Y run 1.0-3.0 mm; Z runs 1.0-6.0 mm; all default to 2.0 in 0.1 steps."""
        assert PREVIEW_VOXEL_SIZE_RANGES == ((1.0, 3.0), (1.0, 3.0), (1.0, 6.0))
        assert PREVIEW_VOXEL_SIZE_STEP == 0.1
        assert DEFAULT_PREVIEW_VOXEL_SIZE == (2.0, 2.0, 2.0)
