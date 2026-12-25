"""Known-geometry and evidence isolation tests for the offline facade experiment."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'diagnostics'))
import wall as w


RIG = [('front', 2.48, 0, .85, 0), ('rear', -2.48, 0, .85, 180),
       ('left', .65, -1.14, 1.15, -90), ('right', .65, 1.14, 1.15, 90)]


def synthetic_frame(t, lateral, actual=18., blank=False):
    """Front-facing infinite plane. Render each fish independently by inverse rays."""
    pose = np.eye(4)
    pose[1, 3] = lateral
    centers, axes = w.cameras(RIG, pose, np.eye(4), 'cpu')
    y, x = torch.meshgrid(*[(torch.arange(640)+.5-320)/320]*2, indexing='ij')
    r = torch.hypot(x, y)
    a = torch.pi/2*r
    direction = torch.stack([a.cos(), a.sin()*x/r, -a.sin()*y/r], -1)
    data = []
    for pos, rot in zip(centers, axes):
        u = direction @ rot
        p = pos + u * ((actual-pos[0])/u[..., :1].clamp_min(.01))
        s, h = p[..., 1], p[..., 2]
        tone = 125 + 37*torch.sin(7*s+2*h) + 46*torch.cos(3*h-s) + 34*torch.sin(3*s-4*h)
        tone[(r >= 1) | (u[..., 0] <= 0)] = 0
        data.append(tone.repeat(3, 1, 1))
    image = torch.stack(data)
    if blank:
        image.fill_(128)
    return w.Frame(t, pose, image, torch.full((4, 320*320), torch.inf),
                   torch.full((4, 320*320), -1, dtype=torch.long))


def synthetic_wall(nominal=16.):
    grid = w.rays('cpu')
    depth = (nominal + 8) / grid[..., 0]
    pt = torch.tensor(w.ORIGIN) + grid * depth[..., None]
    valid = (pt[..., 1].abs() < 4) & (pt[..., 2] > 0) & (pt[..., 2] < 6)
    element = dict(instance=1024, semantic=3, form='box', center=[nominal+1,0,3], half=[1,5,3],
                   rotation=np.eye(3).tolist())
    boxes = w.Boxes(dict(elements=[element]), 'cpu')
    return boxes.surfaces(3*valid.int(), 1024*valid.long(), depth, grid, np.eye(4))


class WallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.wall = synthetic_wall()

    def test_coordinate_and_side(self):
        wall = self.wall
        self.assertTrue((wall.face == 6*1024).all())
        self.assertTrue((wall.normal[:, 0] == -1).all())
        pose = np.eye(4)
        c, axes = w.cameras(RIG, pose, pose, 'cpu')
        xyz = c + 10*axes[:, 0]
        uv, _ = w.project(xyz, c, axes)
        torch.testing.assert_close(uv[torch.arange(4), torch.arange(4)], torch.zeros(4,2), atol=1e-6, rtol=0)
        # A half turn must not move a world point when the pose is composed back.
        pose[:2, :2] *= -1
        old, _ = w.cameras(RIG, pose, np.eye(4), 'cpu')
        torch.testing.assert_close(old[:, :2], -c[:, :2])

    def test_sampler(self):
        y, x = torch.meshgrid(*[torch.arange(640.)]*2, indexing='ij')
        data = torch.stack([torch.stack([x, y, x*0+i]) for i in range(4)])
        cam = torch.arange(4)
        centers = torch.tensor([[10,2],[100,180],[312,501],[615,310]]).float()
        grid = (centers-319.5)/320
        expected = torch.cat([centers,cam[:,None]],1)
        torch.testing.assert_close(w.packed_sample(data,cam,grid[:,None])[:,0], expected, atol=.0003,rtol=0)
        result,_=w.kernel(data,cam,grid)
        torch.testing.assert_close(result,expected,atol=.05,rtol=0)

    def test_history_parallax(self):
        wall = self.wall
        frames = [synthetic_frame(10,0.),synthetic_frame(6,1.6),synthetic_frame(0,3.2)]
        src = w.Sources(frames,RIG)
        res = w.reconstruct(wall,src)
        z = res['z']
        fw = z*wall.ray[:,0:1]+w.ORIGIN[0]
        print('synthetic median x',fw.median(0).values.tolist(),flush=True)
        self.assertLess((fw[:,2]-18).abs().median(),.20)
        self.assertTrue(res['history'].any())
        self.assertLess((fw[:,0]-16).abs().max(),1e-4)
        # The side fisheyes see the outer parts of the wall at grazing angles.
        self.assertLess((fw[:,1]-18).abs().median(),.20)
        self.assertTrue(torch.equal(res['cam'],torch.zeros_like(res['cam'])))

    def test_single_visible_camera(self):
        # Point the other cameras away. A single present view cannot establish depth.
        rig = RIG[:1] + [(*c[:4],180) for c in RIG[1:]]
        frames = [synthetic_frame(10,0.),synthetic_frame(6,1.6),synthetic_frame(0,3.2)]
        res = w.reconstruct(self.wall,w.Sources(frames,rig))
        fw = res['z']*self.wall.ray[:,0:1]+w.ORIGIN[0]
        self.assertTrue(torch.equal(fw[:,0],fw[:,1]))
        self.assertLess((fw[:,2]-18).abs().median(),.20)

    def test_blank_and_no_history(self):
        wall = self.wall
        first, old = synthetic_frame(4,0.,blank=True),synthetic_frame(0,2.,blank=True)
        for frames in ([first],[first,old]):
            res = w.reconstruct(wall,w.Sources(frames,RIG))
            self.assertTrue((res['z']==wall.depth[:,None]).all())
            self.assertTrue((res['rgb']==128).all())
        with self.assertRaises(AssertionError):
            w.Sources([old,first],RIG)

    def test_tile_boundaries(self):
        ids = torch.tensor([1,2,1,1])
        uv = torch.tensor([[0.,0.],[0.,0.],[0.,-1.],[0.,3.]])
        self.assertEqual(len(torch.unique(w.tile_number(ids,uv))),4)


if __name__=='__main__':
    unittest.main(verbosity=2)
