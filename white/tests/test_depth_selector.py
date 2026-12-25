"""Training-free selector tests. Source white/env.sh and use bounded_run.py."""
from pathlib import Path
import inspect
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'diagnostics'))
from depth_choice import choose, target_rays
from depth_selector import Selector, observe, decide, permutation, predict, STEPS


class SelectorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(4127)
        cls.rig = torch.tensor([[2.48, 0, .85, 0], [-2.48, 0, .85, 180],
                                [.65, -1.14, 1.15, -90], [.65, 1.14, 1.15, 90]])
        cls.rays = target_rays(4)[:, 24:124:10, 4:320:12]
        cls.origin = torch.tensor([-8., 0, 6])[:, None, None, None]
        cls.d = torch.full_like(cls.rays[0], 30.)
        cls.mask = torch.ones_like(cls.d, dtype=torch.bool)
        y, x = torch.meshgrid(torch.arange(640), torch.arange(640), indexing='ij')
        cls.image = torch.stack([torch.stack((x/4, y/4, torch.full_like(x, 50*i)))
                                 for i in range(4)])
        cls.pose = np.eye(4)
        cls.model = Selector().eval()

    def inputs(self, history=()):
        return self.image, self.pose, self.d, self.mask, history, self.rays, self.origin, self.rig

    def test_anchor_order_masks_and_empty(self):
        logits = torch.full((6, 7), -1.)
        valid = torch.ones_like(logits, dtype=torch.bool)
        logits[:4, 3] = 2
        logits[0, 0] = 0
        valid[2, 3] = False
        valid[3, 0] = False
        valid[4] = False
        self.assertEqual(decide(logits, valid).tolist(), [0, 3, -1, -1, -1, -1])
        args = list(self.inputs())
        args[3] = torch.zeros_like(self.mask)
        obs = observe(*args)
        self.assertFalse(obs.valid.any())
        self.assertTrue((predict(self.model, obs)[0] == -1).all())

    def test_projection_masks_and_sampling(self):
        args = self.inputs()
        obs = observe(*args)
        cam, uv, _, usable, raw, *_ = choose(*args)
        self.assertTrue(torch.equal(cam.flatten(), obs.camera))
        self.assertTrue(torch.equal(usable.flatten(1).T, obs.valid))
        self.assertEqual(STEPS, (0, -1, 1, -2, 2, -3, 3))
        sites = torch.arange(cam.numel())
        grid = uv.flatten(2, 3)[obs.camera, :, sites]
        torch.testing.assert_close(obs.uv, grid, atol=0, rtol=0)
        interior = obs.valid & (grid.square().sum(-1) < .98)
        self.assertTrue(interior.any())
        # A horizontal/vertical ramp detects pixel-origin and camera-order errors.
        expected = (grid[interior]*320+319.5)/4
        torch.testing.assert_close(obs.rgb[:, :, 0, 0, :2][interior].float(), expected,
                                   atol=.064, rtol=0)
        torch.testing.assert_close(obs.rgb[:, :, 0, 0][interior],
                                   raw.permute(2, 3, 0, 1).reshape(-1, 7, 3)[interior].half())
        args = list(args)
        args[2] = self.d*10
        far = observe(*args)
        self.assertFalse(far.valid[:, 5].any())  # 1/300 - 3/600 is negative

    def test_causal_history_and_label_isolation(self):
        self.assertEqual(list(inspect.signature(self.model.forward).parameters), ['rgb', 'geometry'])
        self.assertEqual(list(inspect.signature(observe).parameters),
                         ['fish','ego','depth','eligible','history','rays','origin','rig'])
        item = (self.image, self.pose)
        blank = (torch.zeros_like(self.image), self.pose)
        for n in range(3):
            obs = observe(*self.inputs([item]*n))
            self.assertFalse(obs.past_valid.any())
            self.assertFalse(obs.rgb[:, :, 1].any())
        full = observe(*self.inputs([item]*3))
        changed = observe(*self.inputs([item, blank, blank]))
        self.assertTrue(full.past_valid.any())
        self.assertTrue(torch.equal(full.rgb, changed.rgb))
        self.assertTrue(torch.equal(full.rgb[:, :, 0][full.past_valid],
                                    full.rgb[:, :, 1][full.past_valid]))
        altered = observe(*self.inputs([blank, item, item]))
        self.assertFalse(torch.equal(full.rgb, altered.rgb))
        self.assertTrue(torch.equal(full.geometry, altered.geometry))

    def test_permutation_preserves_camera_and_masks(self):
        obs = observe(*self.inputs())
        index = permutation(obs, np.random.default_rng(4127))
        identity = torch.arange(len(index))
        self.assertTrue(torch.equal(index.sort().values, identity))
        self.assertFalse(torch.equal(index, identity))
        for value in (obs.camera, obs.valid, obs.past_valid):
            self.assertTrue(torch.equal(value[index], value))
        self.assertTrue(torch.equal(predict(self.model, obs)[1],
                                    predict(self.model, obs, identity)[1]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
