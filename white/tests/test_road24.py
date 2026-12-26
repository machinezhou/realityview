"""Small geometric examples, independent of the private streams and model weights."""
import unittest
import numpy as np

from diagnostics.outdoor24 import predict
from diagnostics.road24 import Scene,body_mask,indices,CELL,HALF
from diagnostics.road24_check import first_intersection,surface_error
from diagnostics.surface_visibility import directions,possible


class SceneTests(unittest.TestCase):
    def test_optical_normal_and_surface_facing(self):
        # A low, forward-facing camera sees the front of a box but not its roof.
        class Lens:
            center=np.array([0.,0.,.8])
            def project(self,d):
                return None,d[:,0]>0
        normals=directions(np.array([[0.,0.,-1.],[0.,-1.,0.],[0.,0.,-1.]]),np.eye(4))
        np.testing.assert_allclose(normals,[[-1.,0.,0.],[0.,0.,1.],[-1.,0.,0.]])
        points=np.array([[3.,0.,.5],[4.,0.,1.6],[-3.,0.,.5]])
        self.assertEqual(possible([Lens()],points,normals).tolist(),[[True,False,False]])

    def test_unknown_far_from_ground(self):
        scene=Scene()
        with self.assertRaises(ValueError):
            scene.extract(np.eye(4))
        x,y=np.mgrid[-5:6,-4:5]
        xyz=np.c_[x.ravel()+.15,y.ravel()+.15,np.zeros(x.size)]
        xyz=np.repeat(xyz,2,axis=0)
        scene.update(xyz,np.zeros(len(xyz),bool))
        cells,z,boxes,_=scene.extract(np.eye(4))
        self.assertFalse(len(boxes))
        delta=surface_error(np.array([[1.,.1,.12],[24.,8.,0.]]),cells,z,CELL,HALF)
        self.assertAlmostEqual(delta[0],-.12)
        self.assertTrue(np.isnan(delta[1]))
        self.assertEqual(indices(np.array([-.01,.01])).tolist(),[HALF-1,HALF])

    def test_disjoint_height_bands_and_freespace(self):
        scene=Scene()
        x,y,z=np.meshgrid([5.25,5.75,6.25],[.25],[.75,3.25])
        xyz=np.repeat(np.c_[x.ravel(),y.ravel(),z.ravel()],7,axis=0)
        dist=np.full_like(scene.cover,6.)
        green=np.ones(len(xyz),bool)
        scene.update(xyz,green)
        self.assertFalse(len(scene.vertical(dist)[0]))
        scene.update(xyz,green)
        boxes,_=scene.vertical(dist)
        self.assertEqual(len(boxes),6)
        self.assertTrue(np.all((boxes[:,3]<=1)|(boxes[:,2]>=3)))
        prior=set(boxes[:,5])
        scene.trace(np.array([.25,.25,3.25]),np.tile([10.25,.25,3.25],(100,1)))
        boxes,_=scene.vertical(dist)
        self.assertEqual(len(boxes),3)
        self.assertEqual(set(boxes[:,5]),prior)
        self.assertTrue((boxes[:,3]<=1).all())

    def test_foreground_mask_and_ray_check(self):
        cars=[dict(matrix=np.eye(4).tolist(),size=[4,2,1.5])]
        m=body_mask(np.array([[1.,0.,.5],[1.,0.,3.],[5.,0.,1.]]),cars)
        self.assertEqual(m.tolist(),[False,True,True])
        origin=np.array([0.,.25,2.])
        xyz=np.array([[4.,.25,2.],[8.,.25,2.],[9.,12.,2.]])
        hit=first_intersection(origin,xyz,np.array([[4.25,.25,1.,3.,8.,1024.]]),.5)
        self.assertEqual(hit.tolist(),[0.,-4.,np.inf])

    def test_scan_age_and_visual_increment_differ(self):
        prev=np.eye(4)
        prev[0,3]=.3
        pose,source=predict(np.eye(4),[np.array([2.,0.,0.])],.15,prev,
                            dict(yaw_rad=0.,shift_m=[.3,0.]),scan_age=.3)
        self.assertEqual(source,'visual')
        self.assertAlmostEqual(pose[0,3],.6)


if __name__=='__main__':
    unittest.main()
