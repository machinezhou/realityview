"""Synthetic checks for static shapes, geometry ownership and independent rays."""
import unittest
import numpy as np

from diagnostics.street_scene import FIRST,fit,vertices,residual,active
from diagnostics.street_check import hits
from diagnostics.street_paint import stripe,ground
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

    def test_activation_and_crown(self):
        tree=fit(dict(self.review,semantic=7,radius=1.6),self.cloud,FIRST)
        tree.update(since=2,ns=20)
        layer=dict(elements=[tree])
        self.assertEqual(active(layer,1,30),[])
        self.assertEqual(active(layer,2,19),[])
        self.assertEqual(active(layer,2,20),[tree])
        boxes=np.array([[5,0,0,4,8,1024],[5,1,3,4,7,1025],[5,1,0,1,8,1025]],float)
        rr=residual(boxes,[tree])
        np.testing.assert_array_equal(rr[:,5],[FIRST,FIRST,1025+FIRST//2])
        self.assertEqual(rr[0,2],2.5)
        self.assertLess(vertices([tree])[:,1].max(),.2)

    def test_road_evidence(self):
        profile=np.full((30,23,3),120,'u1')
        profile[:,8:15,:]=185
        self.assertTrue(stripe(profile))
        profile[:,:5,:]=178
        self.assertFalse(stripe(profile))
        p=np.column_stack([np.zeros(12),np.linspace(-.4,.4,12),np.zeros(12)])
        self.assertTrue(ground(p,np.zeros(2),np.array([1.,0.])))
        p[p[:,1]>0,2]=.15
        self.assertFalse(ground(p,np.zeros(2),np.array([1.,0.])))

    def test_bands(self):
        element=fit(self.review,self.cloud,FIRST)
        boxes=np.array([[5,0,0,3,8,1024],[5,0,6,7,7,1024],[5,1,0,2,8,1025]])
        expected=boxes[1:].copy()
        expected[1,-1]+=FIRST//2
        np.testing.assert_array_equal(residual(boxes,[element]),expected)
        with self.assertRaises(ValueError):
            residual(np.array([[1,2,0,4,7,FIRST]]),[element])


if __name__=='__main__':
    unittest.main()
