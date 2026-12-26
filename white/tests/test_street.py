"""Synthetic checks for static shapes, geometry ownership and independent rays."""
import unittest
import numpy as np

from diagnostics.street_scene import FIRST,fit,vertices,residual
from diagnostics.street_check import hits
from scenery import shape


class Street(unittest.TestCase):
    def setUp(self):
        self.cloud=np.column_stack([np.full(30,5.),np.zeros(30),np.linspace(.5,3.,30)])
        self.review=dict(semantic=4,xy=[5.,0.],radius=.08,height=5.,extent='estimate')

    def test_evidence(self):
        for cloud in (self.cloud[:5],self.cloud+[0,1,0],self.cloud* [1,1,.1]):
            with self.assertRaises(ValueError):
                fit(self.review,cloud,FIRST)
        with self.assertRaises(ValueError):
            fit(dict(self.review,semantic=3,end=[10,0]),self.cloud,FIRST)

    def test_tags_and_depth(self):
        element=fit(self.review,self.cloud,FIRST)
        v=vertices([element])
        self.assertTrue((v[:,3]==-(4*65536+FIRST)).all())
        d=hits(np.array([0.,0.,1.]),np.array([[1.,0.,0.],[-1.,0.,0.],[0.,0.,1.]]),
               shape(element).reshape(-1,3,3))
        self.assertAlmostEqual(d[0],4.92)
        self.assertTrue(np.isinf(d[1:]).all())

    def test_bands(self):
        element=fit(self.review,self.cloud,FIRST)
        boxes=np.array([[5,0,0,3,8,1024],[5,0,6,7,7,1024],[5,1,0,2,8,1025]])
        np.testing.assert_array_equal(residual(boxes,[element]),boxes[1:])
        with self.assertRaises(ValueError):
            residual(np.array([[1,2,0,4,7,FIRST]]),[element])


if __name__=='__main__':
    unittest.main()
