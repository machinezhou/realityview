"""Checks for one-way sensor degradation and unknown geometry."""
import unittest

import numpy as np
import torch

from diagnostics.coverage_control import restricted
from diagnostics.street_unknown import withhold


class Inputs(unittest.TestCase):
    def test_degradation(self):
        field=torch.ones((1,2,3))
        mask=torch.ones((4,2,3),dtype=torch.bool)
        mask[0,1,1]=False
        fish=torch.ones((1,4,3,2,3))
        planes=field[:,None].expand(1,3,2,3)
        signal=torch.ones((1,6))
        x=(fish,field,planes,torch.tensor([[[5,6,8],[2,4,7]]]),field,planes,planes,signal)
        lens,blank,common=restricted(x,mask)
        self.assertTrue((lens[0][0,0,:,1,1]==-1).all())
        self.assertTrue(fish.eq(1).all())
        self.assertTrue(lens[-1].eq(1).all())
        self.assertTrue(blank[-1].eq(0).all())
        self.assertTrue(blank[1].eq(1).all())
        for orig,v in zip(x[1:7],common[1:7]):
            self.assertTrue(v[...,0,:].eq(0).all())
            self.assertTrue(torch.equal(orig[...,1,:],v[...,1,:]))

    def test_unknowns(self):
        sample=dict(semantic=np.array([[8,7,3]]),instance=np.array([[32345,1389,60002]]),
                    z=np.array([[9.,8.,12.]]),attributes=np.ones((1,3,4),int))
        unknown=withhold(sample)
        self.assertEqual(unknown.tolist(),[[True,False,False]])
        for field in sample.values():
            self.assertTrue((field[unknown]==0).all())
            self.assertTrue((field[~unknown]>0).all())
        with self.assertRaises(AssertionError):
            withhold(dict(instance=np.array([1024]),semantic=np.array([8])))


if __name__=='__main__':
    unittest.main()
