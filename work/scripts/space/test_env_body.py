"""Synthetic regression checks for the host body and nearby real actors."""
import unittest
import numpy as np
from env_motion import body_samples,column,expand,OFFSET


class BodyTest(unittest.TestCase):
    def setUp(self):
        self.rig = np.repeat(np.eye(4)[None],4,axis=0)
        self.rig[:,:3,3] = [(2.5,0,.85),(-2.5,0,.85),(.65,1.14,1.15),(.65,-1.14,1.15)]
        self.past = np.repeat(self.rig[None],2,axis=0)
        self.past[:,:,0,3] -= np.array([1.5,2.5])[:,None]
        self.rays = np.zeros((4,2,2,3))
        self.ranges = np.zeros((4,2,2))
        self.cell = column(-1.6,-.97)
        self.seed = np.zeros((2*OFFSET,2*OFFSET),bool)
        self.seed[self.cell] = True
        self.seen = self.seed.astype('i')
        self.sample(-.97)
        self.history = np.repeat(self.ranges[None],2,axis=0)

    def sample(self,y):
        delta = np.array([-1.6,y,.5])-self.rig[3,:3,3]
        self.ranges[3,0,0] = np.linalg.norm(delta)
        self.rays[3,0,0] = delta/self.ranges[3,0,0]

    def suppress(self):
        return body_samples(self.rays,self.ranges,self.rig,self.past,self.history,
                            self.seed,self.seen)

    def test_host_and_overlapping_actor(self):
        self.seed[310,312] = True
        self.seen[310,312] = 3
        omit,ids = self.suppress()
        self.assertEqual(ids.tolist(),[12])
        self.assertEqual(int(omit.sum()),1)
        self.assertTrue(omit[self.cell])
        self.assertTrue(expand(self.seed&~omit)[self.cell])

    def test_mixed_evidence(self):
        self.seen[self.cell] += 1
        self.assertFalse(self.suppress()[0].any())

    def test_unstable_depth(self):
        self.history[1,3,0,0] += .08
        self.assertFalse(self.suppress()[0].any())

    def test_stationary_rig(self):
        self.past[:] = self.rig
        self.assertFalse(self.suppress()[0].any())

    def test_parallel_neighbour(self):
        self.sample(-1.5)
        self.seed[:] = False
        self.seed[column(-1.6,-1.5)] = True
        self.seen = self.seed.astype('i')
        self.history[:] = self.ranges
        self.assertFalse(self.suppress()[0].any())


if __name__=='__main__':
    unittest.main()
