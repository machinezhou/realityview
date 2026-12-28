"""Synthetic controls for depth, view assignment, temporal swaps and counting."""
import unittest

import numpy as np
import torch

from diagnostics.path36_compare import magnitude
from diagnostics.path36_rays import edges, first, project
from diagnostics.path36_seen import cuts
from diagnostics.path36_seen_score import selected
from diagnostics.path36_split import replace


class PathProbes(unittest.TestCase):
    def test_axial_depth_and_fisheye_signs(self):
        cams = np.stack([np.eye(4), np.eye(4)])
        cams[1, 0, 3] = -3
        f = 640/np.tan(np.deg2rad(55))
        uv, forward, radial = project(cams, 639.5+np.array([0, f, 0]),
                                      359.5+np.array([0, 0, f]), np.full(3, 2.))
        np.testing.assert_allclose(uv[0], [[319.5, 319.5], [479.5, 319.5], [319.5, 479.5]])
        np.testing.assert_allclose(radial[0], [2, np.sqrt(8), np.sqrt(8)])
        self.assertTrue(forward[0].all())
        self.assertFalse(forward[1].any())

    def test_owner_cannot_wrap_to_opposite_border(self):
        surfaces = np.zeros((2, 640, 640, 2), dtype="f4")
        surfaces[0, 2, 639] = [8, 4]
        surfaces[1, 2, 639] = [1, 3]
        xy = np.broadcast_to([[-1, 2], [639, 2]], (2, 2, 2))
        depth, owner = first(surfaces, xy)
        np.testing.assert_array_equal(depth, [[0, 8], [0, 1]])
        np.testing.assert_array_equal(owner, [[-1, 4], [-1, 3]])

    def test_one_lens_for_both_ends_and_no_contrast_cherry_picking(self):
        x, y = np.array([2, 6, 10, 18]), np.full(4, 2)
        support = np.array([[1, 1, 0, 1], [1, 1, 0, 1]], bool)
        mass = np.array([[.8, .7, .4, .9], [.2, .3, .6, .1]])
        ref = np.array([0., 40., 90., 10.])
        values = np.stack([-ref, ref])
        counts = edges(x, y, 4, support, mass, [ref, values])
        self.assertEqual(counts.tolist(), [[1, 1, 1, 0, 0, 1]]*2)
        support[0, 0] = False
        support[1, 1] = False
        self.assertFalse(edges(x, y, 4, support, mass, [ref, values]).any())

    def test_magnitude_is_not_signed_recovery(self):
        a = np.zeros((3, 4, 3), dtype="u1")
        a[:, 1] = 21
        mask = np.ones((3, 4), dtype=bool)
        mask[:, 0] = False
        self.assertEqual(magnitude([a, 255-a, a*0], mask), [3, 3, 0])

    def test_swap_does_not_modify_running_histories(self):
        a = [dict(E5=torch.tensor([0., 5.]))]*2
        b = [dict(E5=torch.tensor([1., 9.]))]*2
        mask = torch.tensor([True, False])
        self.assertEqual(replace(a, b, mask)[1]["E5"].tolist(), [1., 5.])
        self.assertEqual(replace(a, None, ~mask)[0]["E5"].tolist(), [0., 0.])
        self.assertEqual(a[1]["E5"].tolist(), [0., 5.])
        self.assertEqual(b[0]["E5"].tolist(), [1., 9.])

    def test_pair_split_and_interrupted_track(self):
        class Dataset:
            clips = [0, 1, 2]
            pairs = {0: (0, 1), 1: (0, 1)}

            def __len__(self):
                return len(self.clips)*25
        ds = Dataset()
        result = cuts(ds, np.arange(len(ds))+len(ds)*16)
        self.assertEqual([result[0, 0], result[1, 2], result[1, 4], result[2, 0]], [2, 2, 4, 4])
        rows = np.array([[t, 3, 0, -3, 0, 1000, 1000, 960] for t in (0, 1, 3, 4)])
        self.assertEqual(selected(rows, False).tolist(), [1, 4])


if __name__ == "__main__":
    unittest.main()
