"""
Pure unit tests for the DTI-ALPS ROI-placement science.

These exercise the placement *science* at the pure-function seam in
``dti_alps.processing.roi_placement`` -- the mask creators, the quality score,
and the joint pair-adaptation all take pre-built NumPy arrays and return
masks/tuples, so no FSL, MRtrix3, or sample ``.nii.gz`` files are needed.
Expected values are computed *by hand* from the placement rules (the inclusive
boundary, purity, the crossing-fiber penalty, the pair-offset constraint), making
each test an independent oracle -- it proves the rule is right rather than
freezing whatever the code currently emits.

Model: ``tests/test_alps_calculation.py`` -- pure, class-grouped, no external
tools, hand-computed oracles.
"""

import math

import numpy as np
import pytest

from dti_alps.processing.constants import ADAPTIVE_SEARCH_RANGE, AdaptiveSearchConfig
from dti_alps.processing.roi_placement import (
    adaptive_roi_pair_placement,
    calculate_roi_quality,
    create_sphere_mask,
    create_square_mask,
    find_mask_centroid,
)


def _true_coords(mask: np.ndarray) -> set[tuple[int, int, int]]:
    """The set of (x, y, z) voxels that are True in a mask."""
    return {tuple(int(c) for c in coord) for coord in zip(*np.where(mask))}


class TestSphereMask:
    """create_sphere_mask -- mm-distance membership, inclusive boundary."""

    def test_isotropic_membership_and_inclusive_boundary(self):
        # 8^3 volume, centre (4,4,4), 1mm isotropic voxels, radius 2mm.
        mask = create_sphere_mask((8, 8, 8), (4, 4, 4), 2.0, (1.0, 1.0, 1.0))
        # A voxel at EXACTLY radius (dist 2.0mm) is included: membership is
        # dist_sq <= r^2, so this pins the <= (not <) and guards a silent
        # ROI-size change.
        assert mask[6, 4, 4]  # (x-4)=2 -> 2.0mm == radius -> present
        assert mask[4, 6, 4]
        assert mask[4, 4, 6]
        # Just beyond the radius is excluded.
        assert not mask[7, 4, 4]  # 3.0mm > 2.0mm
        # The centre is always present.
        assert mask[4, 4, 4]

    def test_anisotropic_voxels_use_mm_not_voxel_distance(self):
        # x voxels are 2mm wide, y/z are 1mm; radius 2mm.
        mask = create_sphere_mask((8, 8, 8), (4, 4, 4), 2.0, (2.0, 1.0, 1.0))
        # x: one voxel = 2mm -> on the boundary (present); two voxels = 4mm (out).
        assert mask[5, 4, 4]
        assert not mask[6, 4, 4]
        # y: two voxels = 2mm -> still on the boundary (present).
        assert mask[4, 6, 4]
        assert not mask[4, 7, 4]

    @pytest.mark.parametrize("voxel_mm", [1.1, 1.7, 2.2, 2.4])
    @pytest.mark.parametrize(("multiple", "voxels"), [(1, 7), (2, 33)])
    def test_boundary_stays_inclusive_with_float32_header_zooms(self, voxel_mm, multiple, voxels):
        # NIfTI headers store voxel sizes as float32, and float32(2.4) is a hair
        # above 2.4 -- voxels exactly on the radius must not drop out.
        vox = tuple(np.float32(v) for v in (voxel_mm, voxel_mm, voxel_mm))
        mask = create_sphere_mask((11, 11, 11), (5, 5, 5), multiple * voxel_mm, vox)
        assert int(mask.sum()) == voxels


class TestSquareMask:
    """create_square_mask -- mm half-length membership on one axial slice, inclusive."""

    VOX2 = (2.0, 2.0, 2.0)

    @pytest.mark.parametrize(
        ("length_mm", "side_voxels"),
        [
            (2.0, 1),  # half 1.0mm: the neighbour at 2mm is out
            (3.5, 1),  # half 1.75mm: still short of the neighbour
            (4.0, 3),  # half 2.0mm == one voxel: neighbour ON the boundary is in
            (7.5, 3),  # half 3.75mm: short of the second neighbour at 4mm
            (8.0, 5),  # half 4.0mm == two voxels: boundary inclusive again
            (10.0, 5),  # half 5.0mm: short of the third neighbour at 6mm
        ],
    )
    def test_block_size_at_inclusive_boundaries_on_2mm_voxels(self, length_mm, side_voxels):
        mask = create_square_mask((11, 11, 11), (5, 5, 5), length_mm, self.VOX2)
        half = side_voxels // 2
        span = range(5 - half, 5 + half + 1)
        # Centred on the centroid, and on the centroid's Z slice only.
        assert _true_coords(mask) == {(x, y, 5) for x in span for y in span}
        assert int(mask.sum()) == side_voxels**2

    def test_anisotropic_voxels_use_mm_not_voxel_distance(self):
        # x voxels 1mm, y voxels 2mm; a 4mm square (half 2mm) spans +-2 voxels
        # in x but only +-1 in y.
        mask = create_square_mask((11, 11, 11), (5, 5, 5), 4.0, (1.0, 2.0, 3.0))
        expected = {(x, y, 5) for x in (3, 4, 5, 6, 7) for y in (4, 5, 6)}
        assert _true_coords(mask) == expected

    @pytest.mark.parametrize("voxel_mm", [1.1, 1.7, 2.2, 2.4])
    def test_boundary_stays_inclusive_with_float32_header_zooms(self, voxel_mm):
        # NIfTI headers store voxel sizes as float32, and float32(2.2) is a hair
        # above 2.2 -- the neighbour exactly on the boundary must not drop out.
        vox = tuple(np.float32(v) for v in (voxel_mm, voxel_mm, voxel_mm))
        mask = create_square_mask((11, 11, 11), (5, 5, 5), 2 * voxel_mm, vox)
        assert int(mask.sum()) == 9

    def test_slice_thickness_never_adds_slices(self):
        # A 10mm square on 1mm-thick slices is still a single axial slice.
        mask = create_square_mask((11, 11, 11), (5, 5, 5), 10.0, (2.0, 2.0, 1.0))
        assert {z for _, _, z in _true_coords(mask)} == {5}

    def test_truncates_at_volume_edge(self):
        # Centre on the x=0 face: the x=-1 column is dropped, leaving 6 voxels.
        mask = create_square_mask((8, 8, 8), (0, 4, 4), 4.0, self.VOX2)
        assert _true_coords(mask) == {(x, y, 4) for x in (0, 1) for y in (3, 4, 5)}


class TestFindMaskCentroid:
    """find_mask_centroid -- integer-rounded mean of set voxels."""

    def test_rounded_mean_of_set_voxels(self):
        mask = np.zeros((8, 8, 8), dtype=bool)
        for c in [(1, 1, 1), (2, 1, 1), (3, 1, 1)]:
            mask[c] = True
        assert find_mask_centroid(mask) == (2, 1, 1)

    def test_empty_mask_returns_none(self):
        # Clean sentinel: an empty/missing ROI has no centroid.
        assert find_mask_centroid(np.zeros((8, 8, 8), dtype=bool)) is None


class TestCalculateRoiQuality:
    """calculate_roi_quality -- purity, direction, FA, crossing-fiber penalty."""

    def _mask_at(self, shape, coords):
        m = np.zeros(shape, dtype=bool)
        for c in coords:
            m[c] = True
        return m

    def test_perfect_projection_roi(self):
        shape = (4, 4, 4)
        coords = [(0, 0, 0), (1, 0, 0)]
        v1 = np.zeros(shape + (3,))
        fa = np.zeros(shape)
        for c in coords:
            v1[c] = [0.0, 0.0, 1.0]  # Z-dominant -> proj-correct
            fa[c] = 0.5
        purity, direction, mean_fa, combined = calculate_roi_quality(
            v1, fa, self._mask_at(shape, coords), "proj"
        )
        assert (purity, direction, mean_fa) == (1.0, 1.0, 0.5)
        assert combined == pytest.approx(0.5)  # 1 * 1 * 0.5

    def test_mixed_purity_and_direction(self):
        shape = (4, 4, 4)
        v1 = np.zeros(shape + (3,))
        fa = np.ones(shape)
        v1[0, 0, 0] = [0.0, 0.0, 1.0]  # proj-correct
        v1[1, 0, 0] = [1.0, 0.0, 0.0]  # X-dominant -> incorrect for proj
        purity, direction, mean_fa, combined = calculate_roi_quality(
            v1, fa, self._mask_at(shape, [(0, 0, 0), (1, 0, 0)]), "proj"
        )
        assert purity == 0.5  # 1 of 2 voxels correct
        assert direction == pytest.approx(0.5)  # mean(|V1_z|) = (1 + 0)/2
        assert mean_fa == 1.0
        assert combined == pytest.approx(0.25)  # 0.5 * 0.5 * 1

    def test_association_roi_uses_y_component(self):
        shape = (4, 4, 4)
        coords = [(0, 0, 0)]
        v1 = np.zeros(shape + (3,))
        fa = np.zeros(shape)
        v1[0, 0, 0] = [0.0, 1.0, 0.0]  # Y-dominant -> assoc-correct
        fa[0, 0, 0] = 1.0
        purity, direction, _, combined = calculate_roi_quality(
            v1, fa, self._mask_at(shape, coords), "assoc"
        )
        assert purity == 1.0
        assert direction == 1.0
        assert combined == pytest.approx(1.0)

    def _penalty_fixture(self, shape, coords, l2_val, l3_val):
        v1 = np.zeros(shape + (3,))
        fa = np.ones(shape)
        l2 = np.zeros(shape)
        l3 = np.zeros(shape)
        for c in coords:
            v1[c] = [0.0, 0.0, 1.0]
            l2[c] = l2_val
            l3[c] = l3_val
        return v1, fa, l2, l3

    def test_crossing_fiber_penalty_fires_above_threshold(self):
        # mean lambda2/lambda3 = 2.0 > 1.8 -> penalty factor sqrt(1.8/2.0).
        shape = (4, 4, 4)
        coords = [(0, 0, 0), (1, 0, 0)]
        v1, fa, l2, l3 = self._penalty_fixture(shape, coords, 2.0, 1.0)
        _, _, _, combined = calculate_roi_quality(
            v1, fa, self._mask_at(shape, coords), "proj", l2, l3
        )
        # base = 1*1*1 = 1.0; penalized by sqrt(1.8/2.0).
        assert combined == pytest.approx(math.sqrt(1.8 / 2.0))

    def test_no_penalty_just_below_threshold(self):
        shape = (4, 4, 4)
        coords = [(0, 0, 0)]
        v1, fa, l2, l3 = self._penalty_fixture(shape, coords, 1.5, 1.0)  # ratio 1.5 < 1.8
        _, _, _, combined = calculate_roi_quality(
            v1, fa, self._mask_at(shape, coords), "proj", l2, l3
        )
        assert combined == pytest.approx(1.0)

    def test_no_penalty_when_l2_l3_absent(self):
        shape = (4, 4, 4)
        coords = [(0, 0, 0)]
        v1, fa, _, _ = self._penalty_fixture(shape, coords, 9.0, 1.0)
        _, _, _, combined = calculate_roi_quality(
            v1,
            fa,
            self._mask_at(shape, coords),
            "proj",  # no l2/l3
        )
        assert combined == pytest.approx(1.0)

    def test_no_penalty_when_all_l3_zero(self):
        # All lambda3 == 0 -> no valid ratio voxels -> penalty skipped (also
        # guards the division by zero).
        shape = (4, 4, 4)
        coords = [(0, 0, 0)]
        v1, fa, l2, l3 = self._penalty_fixture(shape, coords, 5.0, 0.0)
        _, _, _, combined = calculate_roi_quality(
            v1, fa, self._mask_at(shape, coords), "proj", l2, l3
        )
        assert combined == pytest.approx(1.0)

    def test_empty_mask_returns_zeros(self):
        # Clean sentinel for a missing/degenerate ROI.
        shape = (4, 4, 4)
        out = calculate_roi_quality(
            np.zeros(shape + (3,)), np.zeros(shape), np.zeros(shape, dtype=bool), "proj"
        )
        assert out == (0.0, 0.0, 0.0, 0.0)


class TestAdaptiveRoiPairPlacement:
    """adaptive_roi_pair_placement -- joint search, pair-offset constraint, geometric mean.

    Uses sphere shape with a sub-voxel radius (0.5mm in 1mm voxels) so each mask
    is a SINGLE voxel: a position scores > 0 only when centred exactly on a
    planted 'good' voxel, giving clean all-or-nothing reachability on every axis.
    """

    SHAPE = (8, 8, 8)
    VOX = (1.0, 1.0, 1.0)
    R = 0.5  # sub-voxel: mask is the single centre voxel

    def _good_voxel(self, v1, fa, coord, component, fa_val=1.0):
        """Plant a single 'good' voxel: dominant V1 along `component`, FA=fa_val."""
        vec = [0.0, 0.0, 0.0]
        vec[component] = 1.0
        v1[coord] = vec
        fa[coord] = fa_val

    def _empty_fields(self):
        return np.zeros(self.SHAPE + (3,)), np.zeros(self.SHAPE)

    def _adaptive(self, proj_c, assoc_c, v1, fa):
        return adaptive_roi_pair_placement(
            proj_c, assoc_c, v1, fa, self.SHAPE, self.VOX, size_mm=self.R
        )

    def test_finds_geometric_mean_optimum(self):
        v1, fa = self._empty_fields()
        self._good_voxel(v1, fa, (2, 4, 4), 2, fa_val=1.0)  # proj, Z-dominant, score 1.0
        self._good_voxel(v1, fa, (6, 4, 4), 1, fa_val=0.5)  # assoc, Y-dominant, score 0.5
        # Starts offset in Z so the search must move to the optimum.
        rp, ra, pp, ap, combined = self._adaptive((2, 4, 3), (6, 4, 5), v1, fa)
        assert rp == (2, 4, 4)
        assert ra == (6, 4, 4)
        assert pp == 1.0 and ap == 1.0
        assert combined == pytest.approx(math.sqrt(1.0 * 0.5))  # geometric mean

    def test_rejects_constraint_violating_higher_scoring_pair(self):
        v1, fa = self._empty_fields()
        self._good_voxel(v1, fa, (2, 4, 4), 2, fa_val=1.0)  # only proj position, z=4
        self._good_voxel(v1, fa, (6, 4, 4), 1, fa_val=0.5)  # assoc near: pair offset ok, score 0.5
        self._good_voxel(
            v1, fa, (6, 4, 6), 1, fa_val=1.0
        )  # assoc far: higher score, z pair offset 2
        rp, ra, _, _, combined = self._adaptive((2, 4, 4), (6, 4, 5), v1, fa)
        assert rp == (2, 4, 4)
        # The higher-scoring (6,4,6) violates |dz|<=1 against the proj ROI, so the
        # constraint-satisfying (6,4,4) wins despite its lower individual score.
        assert ra == (6, 4, 4)
        assert combined == pytest.approx(math.sqrt(1.0 * 0.5))

    def test_z_search_reaches_plus_or_minus_two(self):
        # Pin the +-2 Z reach: the only proj optimum is 2 voxels away in Z.
        v1, fa = self._empty_fields()
        self._good_voxel(v1, fa, (4, 4, 4), 2, fa_val=1.0)  # proj at z=4
        self._good_voxel(v1, fa, (2, 4, 4), 1, fa_val=1.0)  # assoc, pair offset ok
        rp, ra, _, _, _ = self._adaptive((4, 4, 2), (2, 4, 4), v1, fa)
        assert rp == (4, 4, 4)  # dz=+2 reached
        assert ra == (2, 4, 4)

    def test_z_search_does_not_reach_three(self):
        # +-3 Z is outside the window: the optimum is unreachable, so the search
        # finds nothing scoring > 0 and keeps the originals with score -1.
        v1, fa = self._empty_fields()
        self._good_voxel(v1, fa, (4, 4, 4), 2, fa_val=1.0)  # 3 voxels from start z
        rp, ra, _, _, combined = self._adaptive((4, 4, 1), (2, 4, 4), v1, fa)
        assert rp == (4, 4, 1)  # unchanged -> z=4 not reachable from z=1
        assert combined == -1.0

    def test_y_search_does_not_reach_two(self):
        # +-2 Y is outside the (narrower) Y window -> optimum unreachable.
        v1, fa = self._empty_fields()
        self._good_voxel(v1, fa, (4, 4, 4), 2, fa_val=1.0)  # 2 voxels from start y
        rp, _, _, _, combined = self._adaptive((4, 2, 4), (2, 4, 4), v1, fa)
        assert rp == (4, 2, 4)  # unchanged -> y=4 not reachable from y=2
        assert combined == -1.0

    def test_all_out_of_bounds_neighbourhood_keeps_originals(self):
        # Every search position is out of bounds -> conservative fallback: keep
        # the original centroids, score -1.
        v1, fa = self._empty_fields()
        rp, ra, _, _, combined = self._adaptive((100, 100, 100), (4, 4, 4), v1, fa)
        assert rp == (100, 100, 100)
        assert combined == -1.0

    def test_all_zero_score_neighbourhood_keeps_originals(self):
        # No voxel scores > 0 anywhere (empty fields) -> same conservative
        # fallback as the all-OOB case.
        v1, fa = self._empty_fields()
        rp, ra, _, _, combined = self._adaptive((4, 4, 4), (2, 4, 4), v1, fa)
        assert rp == (4, 4, 4)
        assert ra == (2, 4, 4)
        assert combined == -1.0


class TestAdaptiveSearchConfig:
    """The Adaptive search envelope type -- defaults and the 1-4 invariant."""

    def test_defaults_are_the_historical_values(self):
        c = AdaptiveSearchConfig()
        assert (c.search_x, c.search_y, c.search_z, c.max_pair_y_offset, c.max_pair_z_offset) == (
            3,
            1,
            2,
            1,
            1,
        )

    def test_range_constant_is_one_to_four(self):
        assert ADAPTIVE_SEARCH_RANGE == (1, 4)

    def test_in_range_values_construct(self):
        # Both bounds are inclusive.
        AdaptiveSearchConfig(
            search_x=1, search_y=4, search_z=1, max_pair_y_offset=4, max_pair_z_offset=1
        )

    @pytest.mark.parametrize(
        "field", ["search_x", "search_y", "search_z", "max_pair_y_offset", "max_pair_z_offset"]
    )
    @pytest.mark.parametrize("bad", [0, 5])
    def test_out_of_range_field_raises(self, field, bad):
        with pytest.raises(ValueError):
            AdaptiveSearchConfig(**{field: bad})


class TestEnvelopeSteersSearch:
    """The five knobs are not inert: widening/narrowing changes the outcome.

    Same single-voxel-mask trick as ``TestAdaptiveRoiPairPlacement`` (sub-voxel
    radius) so reachability is clean all-or-nothing on every axis.
    """

    SHAPE = (12, 12, 12)
    VOX = (1.0, 1.0, 1.0)
    R = 0.5

    def _good(self, v1, fa, coord, component, fa_val=1.0):
        vec = [0.0, 0.0, 0.0]
        vec[component] = 1.0
        v1[coord] = vec
        fa[coord] = fa_val

    def _fields(self):
        return np.zeros(self.SHAPE + (3,)), np.zeros(self.SHAPE)

    def test_widened_x_reaches_optimum_the_narrow_window_cannot(self):
        v1, fa = self._fields()
        # Proj optimum sits 4 voxels away in X; assoc optimum at its centroid.
        self._good(v1, fa, (8, 6, 6), 2, 1.0)  # proj, Z-dominant
        self._good(v1, fa, (10, 6, 6), 1, 1.0)  # assoc, Y-dominant, no move
        proj_c, assoc_c = (4, 6, 6), (10, 6, 6)

        # search_x=3 cannot reach dx=+4 -> proj stays, no scoring pair.
        rp_narrow, _, _, _, combined_narrow = adaptive_roi_pair_placement(
            proj_c, assoc_c, v1, fa, self.SHAPE, self.VOX, size_mm=self.R, search_x=3
        )
        assert rp_narrow == (4, 6, 6)
        assert combined_narrow == -1.0

        # search_x=4 reaches it -> proj adapts, real combined score.
        rp_wide, _, _, _, combined_wide = adaptive_roi_pair_placement(
            proj_c, assoc_c, v1, fa, self.SHAPE, self.VOX, size_mm=self.R, search_x=4
        )
        assert rp_wide == (8, 6, 6)
        assert combined_wide > 0

    def test_tighter_z_pair_offset_excludes_a_pair_the_looser_one_admits(self):
        v1, fa = self._fields()
        # Proj optimum at its centroid; the only assoc optimum is 2 voxels away
        # in Z, so it is admissible only when max_pair_z_offset allows a 2-voxel offset.
        self._good(v1, fa, (4, 6, 6), 2, 1.0)  # proj at z=6
        self._good(v1, fa, (8, 6, 8), 1, 1.0)  # assoc at z=8 -> z pair offset 2
        proj_c, assoc_c = (4, 6, 6), (8, 6, 6)

        # Looser pair offset admits the z=8 assoc.
        _, ra_loose, _, _, combined_loose = adaptive_roi_pair_placement(
            proj_c,
            assoc_c,
            v1,
            fa,
            self.SHAPE,
            self.VOX,
            size_mm=self.R,
            search_z=2,
            max_pair_z_offset=2,
        )
        assert ra_loose == (8, 6, 8)
        assert combined_loose > 0

        # Tighter pair offset (=1) excludes it -> no valid scoring pair -> originals.
        _, _, _, _, combined_tight = adaptive_roi_pair_placement(
            proj_c,
            assoc_c,
            v1,
            fa,
            self.SHAPE,
            self.VOX,
            size_mm=self.R,
            search_z=2,
            max_pair_z_offset=1,
        )
        assert combined_tight == -1.0
