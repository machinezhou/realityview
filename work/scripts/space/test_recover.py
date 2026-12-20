"""Small geometry and time-window regressions, independent of the Town02 recording."""
import unittest

import numpy as np
from env_motion import column
from recover_samples import layers, SIZE
from recover_sight import occupied
from recover_volume import blocked, SPAN
from recover_center import centre


class SightTest(unittest.TestCase):
    def test_low_obstacle_and_tall_obstacle_on_either_side(self):
        for sign in (-1,1):
            for lateral in (3.,4.,5.):
                org = np.array([-8.,0.,6.])
                ray = np.array([1.,sign*lateral/10.,-.3])
                x,y = column(2.,sign*lateral)
                heights = np.zeros((SPAN,SPAN),'f')
                heights[x-1:x+2,y-1:y+2] = 2.
                self.assertTrue(occupied(ray,org,18.,heights>0))
                self.assertFalse(blocked(ray,org,18.,heights))
                heights[x-1:x+2,y-1:y+2] = 3.7
                self.assertTrue(blocked(ray,org,18.,heights))

    def test_keep_ego_opaque(self):
        heights = np.zeros((SPAN,SPAN),'f')
        self.assertTrue(blocked(np.array([1.,0.,-.6]),np.array([-8.,0.,6.]),10.,heights))

    def test_off_axis_discontinuity(self):
        # A synthetic fronto-parallel patch crosses the output pixel centre.
        # A break in depth or a moving footprint cannot claim that surface.
        d = np.zeros((SIZE,SIZE),'f')
        v = np.zeros((SIZE,SIZE,3),'f')
        for y in range(382,386):
            for x in range(382,386):
                d[y,x] = 8.
                v[y,x] = [(x-383.5)*.04,(y-383.5)*.04,1.]
        risk = np.zeros_like(d,'B')
        def sample():
            return centre(0,0,8.,np.array([0.,0.,8.]),np.eye(4),v,d,
                          np.diag([10.,10.,1.]),np.zeros(3),risk,0)
        self.assertEqual(sample()[3],1)
        d[:,384:] = 4.
        self.assertEqual(sample()[3],0)
        risk[:,:] = 1
        self.assertEqual(sample()[0],-1)


class TimelineTest(unittest.TestCase):
    def setUp(self):
        key = SIZE*10+10
        self.dep = np.full((1,6),12.,'f')
        self.ids = np.full((1,6),-1,'i')
        self.ids[0,1] = key
        self.key = key
        self.raw = np.full((6,SIZE**2,3),70,'B')
        self.dist = np.full((6,1,SIZE,SIZE),12.,'f')
        self.vec = np.zeros((1,SIZE,SIZE,3),'f')
        self.vec[:,:,:,2] = 1.
        self.guard = np.zeros((6,SPAN,SPAN),'B')
        self.schedule = np.array([True,False,True,False,True,False])

    def result(self):
        return layers(5,self.dep,self.ids,np.zeros_like(self.dep),self.dist,self.vec,
                      np.eye(4)[None],self.guard,self.raw,self.schedule)[0]

    def test_only_skipped_times_can_support_one_another(self):
        self.assertEqual(self.result()[2],0)
        self.ids[0,5] = self.key
        row = self.result()
        self.assertEqual(row[2],12.)
        self.assertEqual(row[3],2)
        self.assertEqual(row[7],0)
        self.raw[0] = 240
        self.assertEqual(self.result()[2],0)

    def test_nearer_current_is_preserved(self):
        self.ids[0,0] = self.ids[0,5] = self.key
        self.dep[0,0] = 5.
        self.assertEqual(self.result()[2],5.)

    def test_consistent_past_is_retained_alongside_a_far_current_sample(self):
        self.ids[0,0] = self.ids[0,5] = self.key
        self.dep[0,0] = 23.
        result = self.result()
        self.assertEqual(result[2],12.)
        self.assertEqual(result[11],23.)


if __name__=='__main__':
    unittest.main()
