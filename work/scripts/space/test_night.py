"""Synthetic, scene-independent checks of range, masking, ray ordering and causality."""
import unittest
import numpy as np
from night_stereo import ranges,correct,solve_pose
from night_volume import cast,START,DIMS,RATE
from night_policy import sample
from night_scene import choose,recolor,HW
from night_clean import stale
from night_front import shadow


class Geometry(unittest.TestCase):
    def test_triangulation(self):
        x,h,b = 1.5,8.,2.3
        alpha,beta = np.arctan2(x,h),np.arctan2(x-b,h)
        a,c = ranges(alpha,alpha-beta,b)
        self.assertAlmostEqual(a,np.hypot(h,x))
        self.assertAlmostEqual(c,np.hypot(h,x-b))

    def test_no_anchor(self):
        a = np.array([[[0.,2.7],[.72,1.6]]],'f')
        np.testing.assert_array_equal(correct(a,np.zeros_like(a)),a)
        pose,step = solve_pose(np.eye(4),[],None,None,None)
        self.assertEqual(step,0)
        np.testing.assert_array_equal(pose,np.eye(4))

    def test_source_projection(self):
        m = np.eye(4)
        m[2,3] = 2.
        p,r = sample(m,0.,0.,7.,False)
        self.assertAlmostEqual(r,5.)
        self.assertIn(p%768,(383,384))
        self.assertLess(sample(m,0.,0.,1.,False)[0],0)

    def test_voxel_order(self):
        occ = np.zeros(DIMS,'uint16')
        hits = np.zeros(DIMS,'B')
        free = np.zeros_like(hits)
        roof = np.zeros(DIMS[:2],'f')
        eye = np.array([0.,0.,6.])
        rays = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,0.,1.]])
        for x in (12,6):
            a,b,c = np.rint((np.array([x,0,6])-START)*RATE).astype(int)
            occ[a,b,c] = 1
            hits[a,b,c] = 10
        r = cast(rays,eye,occ,hits,free,roof)
        self.assertAlmostEqual(r[0,0],6.,places=4)
        self.assertTrue(4<r[1,2]<4.5)
        self.assertEqual(r[2,0],0)

    def test_unknown_cannot_source_colour(self):
        r = np.array([[0.,0.,0.,5.,6.]],'f')
        far = np.array([[10000.]],'f')
        rgb = np.zeros((1,1,3),'B')
        k = np.array([[-1]],'i')
        out = choose(0,np.array([0]),far,k,far,r,rgb,np.zeros(1),False)
        self.assertEqual(out[0,2],0)

    def test_source_byte(self):
        raw = np.array([[[1,2,3]],[[4,5,6]]],'B')
        src = np.full(HW,-1,'i')
        age = np.zeros(HW,'B')
        src[0,:2],age[0,0] = 0,1
        im = recolor(1,src,age,raw,[],None,None)
        np.testing.assert_array_equal(im[0,:2],raw[:,0])
        self.assertFalse(im[1:].any())

    def test_shadow_requires_measured_foreground(self):
        eye = np.array([-8.,0.,6.])
        grid = np.array([[1.,0.,-.3]])
        cams = np.tile(np.eye(4),(4,1,1))
        cams[:,:3,:3] = [[0,0,1],[-1,0,0],[0,-1,0]]
        cams[:,2,3] = 1.
        d = np.zeros((4,768,768),'f')
        def score():
            return shadow(np.array([0]),grid,eye,0.,cams,d,False)[0]
        self.assertEqual(score(),0)
        d[0] = 6.
        self.assertGreaterEqual(score(),2)
        d[1] = 30.
        self.assertEqual(score(),0)
        d[:] = 1.4
        self.assertEqual(score(),0)

    def test_limit_lateral_shadow(self):
        # The wall has measured support only low down. A point three metres
        # behind its visible side lies outside the compact lateral extent.
        grid = np.array([[0.,1.,-.5]])
        eye = np.array([0.,0.,6.])
        cams = np.tile(np.eye(4),(4,1,1))
        cams[:,:3,:3] = [[1,0,0],[0,0,1],[0,-1,0]]
        cams[:,2,3] = 1.
        d = np.zeros((4,768,768),'f')
        for z in (.43,.75,1.07):
            p,r = sample(cams[0],0.,(6-z)*2,z,False)
            d[0].flat[p] = r-3.
        args = (np.array([0]),grid,eye,0.,cams,d,False)
        self.assertEqual(shadow(*args,False)[0],3)
        self.assertEqual(shadow(*args,True)[0],0)

    def test_stale_when_current_sees_through(self):
        camera = np.tile(np.eye(4),(2,5,1,1))
        r = stale(1,np.array([0]),np.array([0]),np.array([1]),np.array([4.]),
                  np.array([[0.,0.,1.]]),np.zeros(3),camera,
                  np.full((2,4,768,768),8.,'f'),np.zeros((2,1,3),'B'),
                  np.zeros((2,640,640),'B'),False)
        self.assertEqual(r[0],1)


if __name__=='__main__':
    unittest.main()
