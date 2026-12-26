"""Synthetic ocam limits, causal activation and rigid surface constraints."""
import itertools
import unittest

import numpy as np

from diagnostics.street_fit import adjust,residual,shell,thin,visible_since
from diagnostics.street_lens import Peripheral
from diagnostics.street_support import opportunities


class Alignment(unittest.TestCase):
    def setUp(self):
        self.shell=shell(np.array(list(itertools.product([-.5,.5],[-.5,.5],[0.,1.]))))
        self.anchor=np.array([0.,0.,0.,4.,1.8,1.5])

    def test_jacobian(self):
        q=np.array([[2.2,.3,.6],[-.3,.75,1.],[1.,-.93,.9]])
        box=self.anchor.copy()
        box[2]=.08
        d,j=residual(q,box,self.shell)
        for i in range(3):
            a=box.copy()
            a[i]+=1.e-6
            pred,_=residual(q,a,self.shell)
            np.testing.assert_allclose((pred-d)*1.e6,j[:,i],atol=2.e-6)

    def test_motion_prior(self):
        y,z=np.mgrid[-.6:.6:.08,.45:1.2:.08]
        samples=np.c_[np.full(y.size,2.15),y.ravel(),z.ravel()]
        q=thin(np.vstack([samples,samples]))
        np.testing.assert_array_equal(adjust(q[:15],self.anchor,self.shell),self.anchor)
        estimate=adjust(q,self.anchor,self.shell)
        self.assertTrue(.10<estimate[0]<.16)
        self.assertAlmostEqual(estimate[1],0.,places=3)
        np.testing.assert_array_equal(estimate[3:],self.anchor[3:])
        np.testing.assert_array_equal(adjust(q+10.,self.anchor,self.shell),self.anchor)

    def test_survey_time(self):
        item=dict(since=2,ns=50,scan='old',images=['a'])
        r=dict(ns=50,previous_scan='old',hashes=['a'])
        self.assertFalse(visible_since(item,1,r))
        self.assertTrue(visible_since(item,2,r))
        with self.assertRaises(ValueError):
            visible_since(item,2,dict(r,previous_scan='later'))

    def test_extended_physical_lens(self):
        r=np.linspace(0,540,8000)
        theta=np.arctan2(r,500-r*r/500)
        inverse=np.polynomial.polynomial.polyfit(theta-np.pi/2,r,14)
        spec=dict(name='front',ocam=[[3,-500.,0.,1/500],[15,*inverse],[510.,920.],
                  [1.,0.,0.],[1024,1856]],matrix=np.eye(4))
        spec['matrix'][:3,3]=[-2,0,-1.]
        cam=Peripheral(spec,np.eye(4))
        angle=np.deg2rad([89.,92.,96.])
        rays=np.c_[np.cos(angle),np.sin(angle),np.zeros(3)]
        uv,valid=cam.project(rays)
        self.assertEqual(valid.tolist(),[True,True,False])
        np.testing.assert_allclose(cam.unproject(uv[:2]),rays[:2],atol=1.e-6)
        self.assertLess(cam.lookup()[2]['max_ray_error'],1.e-5)

    def test_support_requires_front_face_and_valid_neighbours(self):
        rig=[['front',1.,0.,1.,0.]]
        domain=np.ones((1,640,640),bool)
        xyz=np.array([[2.,0.,1.],[2.,0.,1.],[0.,0.,1.]])
        normals=np.array([[-1.,0.,0.],[1.,0.,0.],[1.,0.,0.]])
        self.assertEqual(opportunities(rig,domain,xyz,normals).tolist(),[[True,False,False]])
        domain[0,320,319]=False
        self.assertFalse(opportunities(rig,domain,xyz,normals).any())


if __name__=='__main__':
    unittest.main()
