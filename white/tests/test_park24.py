"""Synthetic tests only, without dataset-specific calibration or frames."""
import unittest

import numpy as np

from diagnostics.park24 import OCam,barriers,calibrate,paint,patch_matches
from diagnostics.real24_review import pts_filter


class ParkCamera(unittest.TestCase):
    def test_direct_inverse_and_orientation(self):
        # A synthetic direct projection, fit inverse independently.
        r=np.linspace(0,500,8000)
        theta=np.arctan2(r,500-r*r/500)
        inverse=np.polynomial.polynomial.polyfit(theta-np.pi/2,r,14)
        spec=dict(name='front',ocam=[[3,-500.,0.,1/500],[15,*inverse],[510.,920.],
                  [1.,0.,0.],[1024,1856]],matrix=np.eye(4))
        spec['matrix'][:3,3]=[-2,0,-1.]
        cam=OCam(spec,np.eye(4))
        uv,valid=cam.project(np.array([[1.,0.,0.],[1.,-1.,0.],[1.,0.,-1.],[-1.,0.,0.]]))
        self.assertEqual(valid.tolist(),[True,True,True,False])
        self.assertAlmostEqual(uv[0,0],920.)
        self.assertGreater(uv[1,0],920.)
        self.assertGreater(uv[2,1],510.)
        self.assertLess(cam.lookup()[-1]['max_ray_error'],1e-5)
        spec['ocam'][1][1]+=2.
        with self.assertRaises(ValueError):
            OCam(spec,np.eye(4))

    def test_earlier_ground_scan(self):
        cams=[]
        for loc in ([0,-2,-1],[0,2,-1],[1,0,-1],[-1,0,-1]):
            T=np.eye(4)
            T[:3,3]=-np.array(loc)
            cams.append(dict(matrix=T))
        xy=np.random.default_rng(9).uniform(-3.,3.,(1000,2))
        cloud=np.c_[xy,-1.9+.01*xy[:,0]]
        base,report=calibrate(dict(cameras=cams),cloud)
        self.assertAlmostEqual(base[2,3],-1.9)
        self.assertGreater(report['inliers'],950)
        self.assertAlmostEqual(np.linalg.det(base[:3,:3]),1.)
        self.assertAlmostEqual(base[1,0],-1.)
        with self.assertRaises(ValueError):
            calibrate(dict(cameras=cams),cloud[:25])

    def test_metric_patch_direction(self):
        texture=np.random.default_rng(1).standard_normal((800,800)).astype('f4')
        self.assertEqual(len(patch_matches(texture,texture)[0]),0)
        texture*=30
        old,new=patch_matches(texture,np.roll(texture,14,axis=0))
        self.assertGreater(len(old),15)
        np.testing.assert_allclose(np.median(old-new,axis=0),[.28,0.],atol=.005)

    def test_wall_veto(self):
        x,z=np.mgrid[1.:6.:.05,.35:2.3:.2]
        cloud=np.c_[x.ravel(),np.full(x.size,3.),z.ravel()]
        self.assertTrue(barriers(cloud))
        self.assertFalse(barriers(cloud[cloud[:,2]<1]))
        view=np.full((800,800,3),190,'u1')
        line=[[[2.,4.],[5.,4.]]]
        self.assertEqual(paint(view,line,np.empty((0,3))),line)
        self.assertEqual(paint(view,line,cloud),[])
        self.assertEqual(paint(view,line,None),[])

    def test_timestamps(self):
        ticks,_=pts_filter([7,180000007,520000007])
        self.assertEqual(ticks,[0,180000,520000])
        with self.assertRaises(ValueError):
            pts_filter([0,99999,99999])


if __name__=='__main__':
    unittest.main()
