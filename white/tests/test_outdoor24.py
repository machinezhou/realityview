"""Synthetic returns for the scan-frame and relative motion convention."""
import unittest
import numpy as np

from diagnostics.outdoor24 import register,planar,predict,select


class GroundMotion(unittest.TestCase):
    def test_short_period_scan_jitter(self):
        velocity=[np.array([v,0.,0.]) for v in (1.,3.,1.,3.)]
        pose,source=predict(np.eye(4),velocity,.1,None,{})
        self.assertAlmostEqual(pose[0,3],.2)
        visual=dict(yaw_rad=0.,shift_m=[.21,0.])
        pose,source=predict(planar(.2,0.,0.),velocity,.1,pose,visual)
        self.assertEqual(source,'visual')
        self.assertAlmostEqual(pose[0,3],.408)
        _,source=predict(np.eye(4),velocity,.1,pose,dict(visual,reason='few matches'))
        self.assertEqual(source,'past scans')

    def test_move_and_turn(self):
        rng=np.random.default_rng(4127)
        u,z=rng.uniform(-9,9,3000),rng.uniform(.4,3.,3000)
        cloud=np.vstack([np.c_[u,u*0+5,z],np.c_[u*0+6,u,z],np.c_[u,u*0-7,z]])
        target=planar(.28,.014,.019)
        step,error=register(cloud,cloud@target[:3,:3].T+target[:3,3],np.eye(4))
        np.testing.assert_allclose(step,target,atol=.001)
        self.assertGreater(error['inliers'],400)
        self.assertLess(error['median_m'],.001)

    def test_exclude_floor_and_insufficient_geometry(self):
        points=np.array([[4,5,0],[0,0,1],[2,7,.6],[5,6,7],[31,0,2],[2.01,7.01,.63]])
        self.assertEqual(len(select(points)),1)
        with self.assertRaises(ValueError):
            register(points,points,np.eye(4))


if __name__=='__main__':
    unittest.main()
