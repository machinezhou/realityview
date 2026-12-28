"""Synthetic ray/footprint checks, independent of the review clip and checkpoint."""
import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class SourceVisibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import source_visibility
        cls.t = torch
        cls.v = source_visibility

    def setUp(self):
        self.source = self.t.zeros(1,1,2,32,32)
        self.uv = self.t.zeros(1,1,1,1,1,2)
        self.target = self.t.tensor(10.)
        self.ids = self.t.tensor(201)

    def set_hit(self, x, y, distance, owner):
        self.source[0,0,:,y,x] = self.t.tensor([distance,owner])

    def allowed(self, stride=None):
        return self.v.visibility(self.source,self.uv,self.uv,self.target,self.ids,stride).item()

    def test_reject_only_known_closer_different_owner(self):
        for distance,owner,keep in [(0,0,True),(2,201,True),(2,0,False),(2,2,False),
                                    (9.6,2,False),(9.8,2,True),(11,2,True)]:
            self.set_hit(16,16,distance,owner)
            self.assertEqual(self.allowed(),keep)
        self.target = self.t.tensor(2.)
        self.set_hit(16,16,1.9,2)
        self.assertTrue(self.allowed())

    def test_blocked_nominal_ray_cannot_escape_by_offset(self):
        self.set_hit(16,16,1,5)
        offsets = self.t.full((1,1,4,1,1,2),.75)
        self.assertFalse(self.v.visibility(self.source,self.uv,offsets,self.target,self.ids).any())

    def test_shifted_ray_only_disables_contaminated_slot(self):
        self.set_hit(16,16,1,5)
        shifted = self.t.full((1,1,4,1,1,2),.75)
        shifted[:,:,2] = 0
        valid = self.v.visibility(self.source,shifted[:,:,:1],shifted,self.target,self.ids)
        self.assertEqual(valid.flatten().tolist(),[True,True,False,True])

    def test_local_convolution_and_bilinear_support(self):
        # At uv=0, A4 neighbours 3 and 4 span [4,25], D1 7 and 8 span [12,19].
        for x,coarse,fine in [(3,True,True),(4,False,True),(12,False,False),
                              (19,False,False),(25,False,True),(26,True,True)]:
            self.source.zero_()
            self.set_hit(x,16,2,7)
            self.assertEqual((self.allowed(4),self.allowed(2)),(coarse,fine))
        # At the exact feature centre, a neighbour with zero bilinear weight must not veto.
        self.uv.fill_(-.125)
        self.source.zero_()
        self.set_hit(22,14,1,6)
        self.assertTrue(self.allowed(4))

    def test_no_clamped_foreground_at_out_of_view_samples(self):
        self.set_hit(31,31,1,7)
        self.uv.fill_(2.)
        self.assertTrue(self.allowed(4))
        self.assertTrue(self.allowed(2))

    def test_nearby_surface_does_not_erase_two_confirmed_hits(self):
        # Target spans a narrow object. A closer neighbour can be in the receptive field.
        self.set_hit(15,16,3,5)
        self.set_hit(16,16,10,201)
        shifted = self.uv.clone()
        shifted[...,0] = 1/8
        self.set_hit(18,16,10,201)
        for stride in (2,4):
            self.assertTrue(self.v.visibility(self.source,self.uv,shifted,self.target,self.ids,stride))
        self.set_hit(18,16,4,5)
        self.assertFalse(self.v.visibility(self.source,self.uv,shifted,self.target,self.ids,4))
        self.set_hit(18,16,0,201)
        self.assertFalse(self.v.visibility(self.source,self.uv,shifted,self.target,self.ids,4))

    def test_unknown_range_does_not_count_as_a_confirmed_road(self):
        self.ids = self.t.tensor(0)
        self.set_hit(15,16,3,5)
        self.assertFalse(self.allowed(4))
        self.set_hit(16,16,9.,0)
        self.assertTrue(self.allowed(4))

    def test_coarse_and_fine_use_separate_depth_and_identity(self):
        # Same optical axes, only one camera has a blocker. Target range = Z in this rig.
        t = self.t
        s = self.v.VisibleSurround([("cam",-8.,0.,6.,0.)]*4,32)
        s.rays = t.tensor([1.,0.,0.]).view(3,1,1)
        source = self.source.expand(1,4,2,32,32).clone()
        source[0,0,0] = 2
        source[0,0,1] = 3
        z = t.full((1,8,8),10.)
        ids = t.full_like(z,201)
        s.sources = source,z,ids
        s.delta = t.zeros(1,4,4,1,1,2)
        d = t.tensor([10.,10.,6.6,6.5]).reshape(1,4,1,1)
        _,coarse = s.project_depth(d)
        self.assertFalse(coarse[:,0].any())
        self.assertTrue(coarse[:,1:].all())
        ids[0,2,2] = 3
        z[0,6,6] = 1.5
        _,fine = s.project_depth(d.expand(-1,-1,2,2),s.rays.expand(-1,2,2))
        self.assertTrue(fine[:,1:].all())
        self.assertEqual(fine[0,0,0].tolist(),[[True,False],[False,True]])
        z[0,4,4] = 0
        self.assertTrue(s.project_depth(d)[1].all())

    def test_reject_missing_geometry(self):
        s = self.v.VisibleSurround([("cam",0.,0.,0.,0.)]*4,32)
        with self.assertRaisesRegex(RuntimeError,"Missing paired"):
            s.project_depth(self.t.ones(1,4,1,1))


@unittest.skipUnless(importlib.util.find_spec("moderngl"), "requires white11")
class SourceFrustum(unittest.TestCase):
    def test_boxes_crossing_cube_face_edges_are_retained(self):
        from rebuild.source_views import visible_tiles
        xyz = np.array([[0,0,10],[0,0,-5],[0,0,105],[10.5,0,10],[0,12,10],[0,-10.5,10]])
        tiles = SimpleNamespace(centers=xyz,radii=np.ones_like(xyz)*.4)
        np.testing.assert_array_equal(visible_tiles(np.eye(4),tiles,1.),[0,3,5])


class RayEvidence(unittest.TestCase):
    def test_another_camera_can_still_see_the_surface(self):
        from diagnostics.occlusion29_rays import evidence
        sensors = {"target":[np.eye(4),{"fov":110}]}
        cameras = [[name] for name in ("front","rear","left","right")]
        for name, in cameras:
            sensors[name+"forward"] = [np.eye(4),{}]
        rig = dict(sensors=sensors,rig=cameras)
        views = np.zeros((4,640,640,2),np.float32)
        views[:,:,:] = [2,3]
        args = (np.array([639.5]),np.array([359.5]),np.array([10.]),np.array([100]),rig,views)
        self.assertTrue(evidence(*args)["all_side"][0])
        views[2,:,:] = [10,100]
        result = evidence(*args)
        self.assertTrue(result["confirmed"][0])
        self.assertFalse(result["all_blocked"][0])
