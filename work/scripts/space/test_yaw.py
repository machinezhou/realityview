"""Independent geometric checks without a simulator, video or scene labels."""
import unittest
import numpy as np
from yaw import level_path,relative,rotate,source_xy,bounds_in_current
from recover_samples import project,SIZE


class YawTest(unittest.TestCase):
    def setUp(self):
        self.poses = np.stack([np.eye(4),np.eye(4)])
        self.poses[1,:2] = [[0,-1,0,7],[1,0,0,3]]

    def test_reproject_source(self):
        level_path(self.poses)
        tr = relative(self.poses,1,np.array([0,1]))
        np.testing.assert_allclose(tr[0],np.eye(4))
        # A source point at (5,11) is now eight metres ahead and two to the left.
        m = tr[1]
        np.testing.assert_allclose(source_xy(m,8.,2.),[5.,11.])
        np.testing.assert_allclose(rotate(m,0.,1.),[1.,0.])
        # Project an off-centre sensor at (5,1) with a ten metre range.
        d = np.zeros((2,4,SIZE,SIZE),'f')
        v = np.zeros((4,SIZE,SIZE,3),'f')
        d[0,0,1,2] = 10.
        v[0,1,2,1] = 1.
        k = np.array([[2.,3.,1.],[-4.,0.,0.],[0.,-4.,0.]])
        lookup = np.full((480,832),-1,'i')
        lookup[3,1] = 0
        basis = tr[:,:3,:3].transpose(0,2,1)@k
        off = np.repeat(((tr@np.array([5.,1.,0.,1.]))[:,:3]@k)[:,None],4,axis=1)
        z,key,_ = project(1,d,v,off,lookup,1,basis)
        self.assertEqual(key.tolist(),[[-1,SIZE+2]])
        self.assertAlmostEqual(z[0,1],8.)

    def test_moving_bounds(self):
        lo,hi = bounds_in_current(self.poses,1,1,[3,4],[5,8],np.array([1.,2.]))
        np.testing.assert_allclose([lo,hi],[[3,1],[7,3]])

    def test_invalid_trajectory(self):
        self.poses[1,2,3] = .2
        with self.assertRaises(AssertionError):
            level_path(self.poses)
        with self.assertRaises(AssertionError):
            relative(self.poses,0,np.array([0,-1]))
