"""Small counterexamples for the two approved changes, independent of the clips."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
from depth import apply_upper, prefer, upper_scale


class DepthPolicy(unittest.TestCase):
    def test_choose_primary_without_losing_fallback(self):
        # Both valid, short only, fallback vs long, missing vs long, neither, long fallback.
        d = prefer(np.array([5, 5, 6, 0, 0, 5]), np.array([15, 0, 15, 15, 0, 6]),
                   np.array([5, 5, 0, 0, 0, 5]), np.array([15, 0, 15, 15, 0, 0]))
        np.testing.assert_array_equal(d, [15, 5, 6, 15, 0, 5])

    def test_sparse_or_disagreeing_overlap(self):
        for ratios in (np.full(99, 1.1), np.tile([.82, 1.18], 400)):
            x = np.zeros(len(ratios))
            region = np.ones(len(x), bool)
            np.testing.assert_allclose(upper_scale(x, region, ratios, region), 1.)

    def test_direction_locality_and_limit(self):
        bearings = np.repeat([0., 12.], 800)
        mask = np.ones(1600, bool)
        factors = upper_scale(bearings, mask, np.repeat([1.2, .95], 800), mask)
        np.testing.assert_allclose(factors, np.repeat([1.15, .95], 800))

    def test_only_existing_upper_returns_change(self):
        # Even a large, consistent set of ground samples cannot set the upper scale.
        wide = np.full((1, 2000), 10., "f")
        main = wide.copy()
        main[:, :900] = 11
        main[:, 900:] = 9
        above = np.arange(2000)[None] < 900
        outside = np.zeros_like(above)
        outside[0, [898, 899, 999]] = True
        main[outside] = 0
        d = np.full_like(wide, 7)
        d[0, 899] = 0
        confidence = np.ones_like(main)
        apply_upper(d, main, confidence, wide, confidence, above, outside, np.full(2000, 6.))
        self.assertAlmostEqual(float(d[0, 898]), 11.)
        self.assertEqual(d[0, 899], 0.)
        self.assertEqual(np.count_nonzero(d != 7.), 2)

    def test_out_of_bounds_keeps_the_existing_distance(self):
        wide = np.full((1, 802), 115., "f")
        main = np.full_like(wide, 120.)
        outside = np.zeros_like(main, dtype=bool)
        outside[0, -1] = True
        main[0, -1] = 0
        wide[0, -1] = 119.
        d = np.full_like(main, 100)
        quality = np.ones_like(d)
        apply_upper(d, main, quality, wide, quality, ~np.zeros_like(outside), outside, np.zeros(802))
        np.testing.assert_array_equal(d, 100.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
