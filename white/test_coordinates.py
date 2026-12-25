"""CPU regression checks. Run white/test_coordinates.py via bounded_run.py."""
import math
import unittest

import torch

from generator import Generator
from ray_search import Search


RIG = [('front', 2.48, 0, .85, 0), ('rear', -2.48, 0, .85, 180),
       ('left', .65, -1.14, 1.15, -90), ('right', .65, 1.14, 1.15, 90)]


class Coordinates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(4127)
        cls.net = Generator(RIG).eval()

    def test_depth_pixel_centres(self):
        # Project the rays back through the pinhole camera, including the trial variant.
        for rays, stride in ((self.net.surround.rays, 8), (self.net.fine_rays, 4),
                             (Search(RIG, shared=True).rays, 8)):
            forward, left, up = rays.double()
            pitch = math.radians(21)
            focal = 640 / math.tan(math.radians(55))
            z = math.cos(pitch)*forward - math.sin(pitch)*up
            down = -math.sin(pitch)*forward - math.cos(pitch)*up
            u = 640 - focal*left/z
            v = 360 + focal*down/z
            y, x = torch.meshgrid(torch.arange(stride//2, 720, stride),
                                  torch.arange(stride//2, 1280, stride), indexing='ij')
            torch.testing.assert_close(u, x.double()+.5, atol=2e-4, rtol=0)
            torch.testing.assert_close(v, y.double()+.5, atol=2e-4, rtol=0)

    def test_legacy_grids_do_not_override_calibration(self):
        state = self.net.state_dict()
        self.net.load_state_dict(state, strict=True)
        state['surround.rays'] = torch.zeros_like(self.net.surround.rays)
        state['angular_grid'] = torch.zeros_like(self.net.angular_grid)
        loaded = Generator(RIG)
        loaded.load_state_dict(state, strict=True)
        self.assertTrue(torch.equal(loaded.surround.rays, self.net.surround.rays))
        self.assertTrue(torch.equal(loaded.angular_grid, self.net.angular_grid))
        del state['gate.weight']
        with self.assertRaisesRegex(RuntimeError, 'gate.weight'):
            loaded.load_state_dict(state, strict=True)

    def test_stationary_history_and_invalidation(self):
        history = torch.randn(1, 3, 90, 160)
        offset = torch.zeros_like(self.net.xy)
        valid = torch.ones(1, 720, 1280, dtype=torch.bool)
        self.assertTrue(torch.equal(history, self.net.warp_history(history, offset, valid)))
        valid[:, 4, 4] = False
        valid[:, -4, -4] = False
        expected = history.clone()
        expected[:, :, 0, 0] = expected[:, :, -1, -1] = 0
        self.assertTrue(torch.equal(expected, self.net.warp_history(history, offset, valid)))

    def test_backward_motion(self):
        # Positive x and negative y in the backward map read from the top right.
        history = torch.zeros(1, 1, 90, 160)
        history[0, 0, 30, 40] = 1
        valid = torch.ones(1, 720, 1280, dtype=torch.bool)
        offset = torch.zeros_like(self.net.xy)
        offset[:, 0, 4::8, 4::8] = 8 / 640
        offset[:, 1, 4::8, 4::8] = -8 / 360
        expected = torch.zeros_like(history)
        expected[0, 0, 31, 39] = 1
        torch.testing.assert_close(self.net.warp_history(history, offset, valid),
                                   expected, atol=2e-5, rtol=0)
        expected[0, 0, 30:32, 39:41] = .25
        torch.testing.assert_close(self.net.warp_history(history, offset/2, valid),
                                   expected, atol=2e-5, rtol=0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
