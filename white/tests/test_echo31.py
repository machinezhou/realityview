"""Counterexamples to image-plane and route-specific visibility rules."""
import importlib.util
import math
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"),"white_fit")
class Volumes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import volume_visibility
        from static_recall import project
        cls.t = torch
        cls.v = volume_visibility
        cls.project = staticmethod(project)

    def test_camera_roundtrip_for_noncardinal_rigs(self):
        t = self.t
        # No dependence on lens index or a front, rear, left, right convention.
        rig = t.tensor([[1.,2.,3.,31.],[-3.,2.,1.,-72.],[1.,-1.,0.,145.]])
        for n in (19,48):
            rays,disk = self.v.source_rays(rig,n)
            y,x = t.where(disk)
            expected = t.stack([x,y],1).float().add(.5).div(n/2).sub(1)
            for i,sensor in enumerate(rig):
                origin = sensor[:3]*sensor.new_tensor([1.,-1.,1.])
                uv,distance,visible = self.project(origin+8*rays[i,y,x],rig[i:i+1])
                t.testing.assert_close(uv[0],expected,atol=2.e-6,rtol=0)
                t.testing.assert_close(distance,t.full_like(distance,8),atol=2.e-6,rtol=0)
                self.assertTrue(visible.all())

    def test_parallel_tangent_behind_and_inside(self):
        t = self.t
        origins = t.tensor([[-3.,0,0],[-3.,1.,0],[-3.,1.001,0],[3.,0,0],[0.,0,0]])
        result = self.v.box_exit(origins,t.tensor([[1.,0.,0.]]),-t.ones(3),t.ones(3))
        self.assertEqual(result.tolist(),[4.,4.,math.inf,math.inf,1.])

    def box(self,distance,scale=1.,angle=0.):
        a = math.radians(angle)
        c,s = math.cos(a),math.sin(a)
        return dict(bottom=[distance,0.,-scale],size=[4*scale,2*scale,2*scale],
                    rotation=[[c,-s,0.],[s,c,0.],[0.,0.,1.]])

    def volume(self,objects):
        rig = self.t.tensor([[0.,0.,0.,0.],[0.,0.,0.,180.]])
        rays,disk = self.v.source_rays(rig,61)
        return self.v.volumes(dict(actors=objects),rig,rays,disk)

    def test_scene_scale_and_distance(self):
        t = self.t
        close = self.volume([self.box(7)])
        far = self.volume([self.box(14)])
        scaled = self.volume([self.box(14,2)])
        self.assertGreater(int((close[:,1]>0).sum()),int((far[:,1]>0).sum()))
        t.testing.assert_close(close[:,1],scaled[:,1])
        t.testing.assert_close(close[:,0]*2,scaled[:,0])
        self.assertFalse(close[1,1].any())
        self.assertTrue(t.isinf(close[:,0,0,0]).all())

    def test_identity_permutation_and_rotation(self):
        t = self.t
        a,b = self.box(7,angle=90),self.box(13)
        first = self.volume([a,b])
        second = self.volume([b,a])
        t.testing.assert_close(first[:,0],second[:,0])
        self.assertEqual(float(first[0,0,30,30]),8)
        self.assertEqual(int(first[0,1,30,30]),1)
        self.assertEqual(int(second[0,1,30,30]),2)
        self.assertEqual(float(self.volume([self.box(7)])[0,0,30,30]),9)

    def test_no_object_or_enclosing_housing(self):
        for objects in ([],[self.box(0)]):
            field = self.volume(objects)
            self.assertTrue(self.t.isinf(field[:,0]).all())
            self.assertFalse(field[:,1].any())

    def test_nearer_surface_and_measured_actor_preserved(self):
        t = self.t
        source = t.tensor([[[[[3.,8.,9.,0.]],[[0.,2048.,4.,0.]]]]])
        original = source.clone()
        bound = t.tensor([[[[[5.,5.,5.,float("inf")]],[[2.,2.,2.,0.]]]]])
        veto = self.v.conservative(source,bound)
        t.testing.assert_close(veto[0,0,1,0],t.tensor([0.,2.,4.,0.]))
        t.testing.assert_close(source,original)
