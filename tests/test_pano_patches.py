import math
import unittest

from tile_delta.pano_patches import (
    Patch,
    analytic_mean_coverage,
    angular_distance,
    attention_pair_ratio,
    band_coverage,
    coverage_stats,
    direction,
    encode_2d,
    encode_3d,
    encoding_distance,
    equirect_area_ratio,
    equirect_patches,
    equirect_stretch,
    fibonacci_sphere,
    gnomonic_radial_scale,
    gnomonic_tangential_scale,
    implied_patch_area_ratio,
    lat_lon,
    mean_coverage_from_redundant,
    patch_corner_angle,
    polar_area_share,
    polar_patch_share,
    pole_pair,
    row_latitudes,
    seam_pair,
    tangent_adjusted_patches,
    tangent_legacy_patches,
)

POINTS = fibonacci_sphere(6000)


class TestSpherePoints(unittest.TestCase):
    def test_fibonacci_unit_and_deterministic(self):
        pts = fibonacci_sphere(500)
        self.assertEqual(pts, fibonacci_sphere(500))
        for p in pts:
            self.assertAlmostEqual(sum(c * c for c in p), 1.0, places=12)

    def test_fibonacci_equal_area_bands(self):
        # Equal-area sampling: half the points have z > 0, a quarter z > 0.5.
        pts = fibonacci_sphere(4000)
        self.assertAlmostEqual(
            sum(1 for p in pts if p[2] > 0) / len(pts), 0.5, delta=0.01)
        self.assertAlmostEqual(
            sum(1 for p in pts if p[2] > 0.5) / len(pts), 0.25, delta=0.01)

    def test_lat_lon_roundtrip(self):
        for lat, lon in [(0.0, 0.0), (0.7, -2.0), (-1.2, 3.0)]:
            got_lat, got_lon = lat_lon(direction(lat, lon))
            self.assertAlmostEqual(got_lat, lat, places=12)
            self.assertAlmostEqual(got_lon, lon, places=12)


class TestPatchGeometry(unittest.TestCase):
    def test_cube_face_solid_angle(self):
        patch = Patch(lat=0.0, lon=0.0, kind="tangent", half_u=1.0, half_v=1.0)
        self.assertAlmostEqual(patch.solid_angle(), 2.0 * math.pi / 3.0,
                               places=12)

    def test_equirect_solid_angles_sum_to_sphere(self):
        patches = equirect_patches(16)
        self.assertAlmostEqual(
            sum(p.solid_angle() for p in patches), 4.0 * math.pi, places=9)
        self.assertAlmostEqual(analytic_mean_coverage(patches), 1.0, places=12)

    def test_equirect_tiles_exactly(self):
        stats = coverage_stats(POINTS, equirect_patches(16))
        self.assertAlmostEqual(stats.mean, 1.0, delta=0.01)
        self.assertGreater(stats.covered, 0.99)
        self.assertLess(stats.redundant, 0.01)

    def test_equirect_polar_squeeze(self):
        self.assertAlmostEqual(equirect_area_ratio(math.radians(60)), 0.5)
        self.assertAlmostEqual(equirect_stretch(math.radians(60)), 2.0)
        patches = equirect_patches(16)
        areas = [p.solid_angle() for p in patches]
        self.assertLess(min(areas) / max(areas), 0.11)

    def test_tangent_patches_all_same_area(self):
        for patches in (tangent_legacy_patches(16),
                        tangent_adjusted_patches(16)):
            areas = {round(p.solid_angle(), 12) for p in patches}
            self.assertEqual(len(areas), 1)

    def test_gnomonic_scale_closed_forms(self):
        self.assertAlmostEqual(gnomonic_radial_scale(0.0), 1.0)
        self.assertAlmostEqual(
            gnomonic_radial_scale(math.radians(60)), 4.0, places=9)
        self.assertAlmostEqual(
            gnomonic_tangential_scale(math.radians(60)), 2.0, places=9)
        # Corner of a small square patch is sqrt(2) times the half-angle.
        self.assertAlmostEqual(
            patch_corner_angle(0.01), math.sqrt(2.0) * 0.01, delta=1e-5)


class TestLayouts(unittest.TestCase):
    def test_legacy_mean_coverage_near_pi_over_2(self):
        # Total tangent area / sphere -> pi/2 as rows grow.
        for rows in (8, 16, 32):
            mean = analytic_mean_coverage(tangent_legacy_patches(rows))
            self.assertAlmostEqual(mean, math.pi / 2.0, delta=0.03)

    def test_legacy_polar_oversampling(self):
        bands = band_coverage(POINTS, tangent_legacy_patches(16))
        equator = bands[0][2]
        polar = bands[-1][2]
        self.assertLess(equator, 1.2)
        self.assertGreater(polar, 6.0)
        stats = coverage_stats(POINTS, tangent_legacy_patches(16))
        self.assertGreaterEqual(stats.max_count, 12)

    def test_adjusted_cuts_count_by_about_a_third(self):
        legacy = tangent_legacy_patches(16)
        adjusted = tangent_adjusted_patches(16)
        ratio = len(adjusted) / len(legacy)
        self.assertTrue(0.60 < ratio < 0.68)
        # Attention pairs fall with the square of the count ratio.
        self.assertAlmostEqual(attention_pair_ratio(ratio), ratio ** 2)

    def test_adjusted_near_unit_coverage(self):
        stats = coverage_stats(POINTS, tangent_adjusted_patches(16))
        self.assertAlmostEqual(stats.mean, 1.0, delta=0.02)
        self.assertLess(stats.redundant, 0.05)
        self.assertGreater(stats.covered, 0.96)
        self.assertLessEqual(stats.max_count, 4)

    def test_adjusted_redundancy_falls_with_resolution(self):
        coarse = coverage_stats(POINTS, tangent_adjusted_patches(8))
        fine = coverage_stats(POINTS, tangent_adjusted_patches(32))
        self.assertLess(fine.redundant, coarse.redundant)
        self.assertGreater(fine.covered, coarse.covered)

    def test_bigger_patches_trade_gaps_for_overlap(self):
        small = coverage_stats(POINTS, tangent_adjusted_patches(16, 0.9))
        big = coverage_stats(POINTS, tangent_adjusted_patches(16, 1.1))
        self.assertLess(small.covered, 0.85)
        self.assertGreater(big.covered, 0.99)
        self.assertGreater(big.redundant, 3 * small.redundant)

    def test_equal_area_rows_do_not_help_adjusted(self):
        # Uniform-sin rows put more rows near the equator, where cos is
        # large, so the cos-scaled count stays high and overlap returns.
        plain = analytic_mean_coverage(tangent_adjusted_patches(16))
        eq = analytic_mean_coverage(
            tangent_adjusted_patches(16, equal_area_rows=True))
        self.assertGreater(eq, plain + 0.15)

    def test_polar_patch_share_vs_area_share(self):
        legacy = tangent_legacy_patches(16)
        adjusted = tangent_adjusted_patches(16)
        area = polar_area_share(60.0)
        self.assertAlmostEqual(area, 1.0 - math.sin(math.radians(60)))
        self.assertGreater(polar_patch_share(legacy), 2.5 * area)
        self.assertLess(polar_patch_share(adjusted),
                        polar_patch_share(legacy))

    def test_row_latitudes(self):
        lats = row_latitudes(4)
        self.assertEqual(len(lats), 4)
        self.assertAlmostEqual(lats[0], -lats[-1])
        eq = row_latitudes(4, equal_area=True)
        # Equal-area bands are wider in latitude near the poles, so the
        # top row centre sits lower than on the uniform-latitude grid.
        self.assertLess(abs(eq[-1]), abs(lats[-1]))


class TestEncodings(unittest.TestCase):
    FREQS = [16.0 * 10000.0 ** (-2.0 * i / 16.0) for i in range(8)]

    def _distances(self, pair):
        p, q = pair
        lp, lq = lat_lon(p), lat_lon(q)
        return (
            angular_distance(p, q),
            encoding_distance(encode_2d(lp[0], lp[1], self.FREQS),
                              encode_2d(lq[0], lq[1], self.FREQS)),
            encoding_distance(encode_3d(p, self.FREQS),
                              encode_3d(q, self.FREQS)),
        )

    def test_3d_encoding_uniform_everywhere(self):
        # Same angular step at the seam, across the pole, and at the
        # equator gives (nearly) the same 3D encoding distance.
        dists = [self._distances(pair)[2] for pair in (
            seam_pair(), pole_pair(),
            (direction(0.0, 0.0), direction(0.0, 0.01)),
        )]
        self.assertLess(max(dists) / min(dists), 1.05)

    def test_2d_encoding_jumps_at_seam_and_pole(self):
        _, seam_2d, seam_3d = self._distances(seam_pair())
        _, pole_2d, pole_3d = self._distances(pole_pair())
        _, eq_2d, _ = self._distances(
            (direction(0.0, 0.0), direction(0.0, 0.01)))
        self.assertGreater(seam_2d, 8 * eq_2d)
        self.assertGreater(pole_2d, 8 * eq_2d)
        self.assertLess(seam_3d, eq_2d)
        self.assertLess(pole_3d, eq_2d)

    def test_integer_frequencies_fix_seam_not_pole(self):
        freqs = [1.0, 2.0, 4.0, 8.0, 16.0]
        p, q = seam_pair()
        lp, lq = lat_lon(p), lat_lon(q)
        seam = encoding_distance(encode_2d(lp[0], lp[1], freqs),
                                 encode_2d(lq[0], lq[1], freqs))
        p, q = pole_pair()
        lp, lq = lat_lon(p), lat_lon(q)
        pole = encoding_distance(encode_2d(lp[0], lp[1], freqs),
                                 encode_2d(lq[0], lq[1], freqs))
        self.assertLess(seam, 0.1)
        self.assertGreater(pole, 5 * seam)


class TestInversion(unittest.TestCase):
    def test_mean_coverage_from_redundant(self):
        self.assertAlmostEqual(mean_coverage_from_redundant(0.0), 1.0)
        self.assertAlmostEqual(
            mean_coverage_from_redundant(0.815), 5.405, delta=0.01)
        self.assertAlmostEqual(
            mean_coverage_from_redundant(0.013), 1.013, delta=0.01)
        with self.assertRaises(ValueError):
            mean_coverage_from_redundant(1.0)

    def test_reported_numbers_imply_shrinking_patches(self):
        # 81.5% -> 1.3% redundant share with only 36.1% fewer patches
        # cannot hold at fixed patch area under the global definition:
        # per-patch area would have to fall to ~29%.
        ratio = implied_patch_area_ratio(0.815, 0.013, 1.0 - 0.361)
        self.assertAlmostEqual(ratio, 0.293, delta=0.01)


if __name__ == "__main__":
    unittest.main()
