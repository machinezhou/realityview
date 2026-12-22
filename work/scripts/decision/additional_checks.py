"""Counterexamples for the two diagnostic controls. No route data."""
import os
os.environ["ARM"] = "test"
import unittest
from itertools import product

import numpy as np

from symmetric import decide, head_to_head, precision
from contact import traversed, extend


class DiagnosticChecks(unittest.TestCase):
    def test_symmetric_or_abstain(self):
        votes = [(0.,0,0,-1),(1.5,3,0,8),(2.5,4,0,12),(.2,1,2,0),
                 (0.,0,3,-1),(1.5,3,2,8),(.35,1,0,0)]
        strengths = [0.,.05,.1,.11,.2]
        for a,b,u,v in product(votes,votes,strengths,strengths):
            self.assertEqual(decide(a,b,u,v),-decide(b,a,v,u))
        self.assertEqual(decide(votes[0],votes[0],0.,0.),0)
        self.assertEqual(decide(votes[4],votes[4],.2,.1),0)
        self.assertEqual(decide(votes[1],votes[0],0.,.2),-1)
        self.assertEqual(decide(votes[4],votes[6],.2,0.),3)
        self.assertEqual(precision(1.,0.,False),0.)
        self.assertEqual(precision(1.,.1,True),0.)

    def test_observation_order(self):
        n = 768**2
        cams = np.tile(np.eye(4),(7,4,1,1))
        cams[:,:,0,3] = np.arange(7)[:,None]
        d = np.empty((7,4*n),"f")
        for i in range(7):
            d[i].fill(np.hypot(10.,6-i))
        raw = np.zeros((7,4*n,3),"B")
        def vote(a,b):
            return head_to_head(6,np.array([2,4,6]),np.zeros(3),np.array([0.,0.,1.]),
                        a,b,raw[6,0],cams,d,raw)
        x,y = vote(10.,18.)
        self.assertEqual(x[1:],(3,0,4))
        self.assertEqual(y[1],0)
        self.assertEqual((y,x),vote(18.,10.))

    def test_swept_position(self):
        poses = np.tile(np.eye(4),(2,1,1))
        poses[1,0,3] = -3
        self.assertTrue(traversed(np.array([-3.,.4,0]),poses))
        self.assertFalse(traversed(np.array([-3.,1.2,0]),poses))

    def test_step_and_contradiction(self):
        k = 10*768+10
        d = np.full(20*768,5.,"f")
        z = np.zeros_like(d)
        gray = np.zeros(len(d),"B")
        votes = np.zeros(len(d),"i1")
        votes[k+5:k+9] = 1
        def value():
            out, why = extend(np.array([k]),d,z,gray,votes,d+1)
            return out[k],why[0]
        self.assertEqual(value(),(6.,3))
        z[k+4] = .09
        self.assertEqual(value(),(5.,0))
        z[k+4] = 0.
        gray[k+4] = 45
        self.assertEqual(value(),(5.,0))
        gray[k+4] = 0
        votes[k-1] = -1
        self.assertEqual(value(),(5.,0))
        votes[k] = 1
        self.assertEqual(value(),(5.,0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
