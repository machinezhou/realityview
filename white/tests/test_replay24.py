"""Small synthetic regression cases for both new evaluators."""
import unittest
import numpy as np
import torch

from diagnostics.real24_prepare import motion
from diagnostics.real24_pose import integrate
from diagnostics.real24_eval import ground_points
from diagnostics.compare24 import measures, ratios
from diagnostics.paired_signal import response


class DirectTransfer(unittest.TestCase):
    def test_lamp_response_mask_and_direction(self):
        base=np.full((1,6,3),50,dtype='u1')
        lit=base.copy()
        lit[0,:,0]=[60,0,45,255,55,255]
        mask=np.array([[True,False]])
        self.assertEqual(response(base,lit,mask),[3,10,5,5,100,-50,50])
        with self.assertRaises(AssertionError):
            response(base,lit,~np.ones_like(mask))

    def test_vehicle_direction_and_odometry_failure(self):
        a=np.linspace(-2,2,20)
        points=np.stack([a,np.sin(a)],1)
        rot=np.array([[np.cos(.03),-np.sin(.03)],[np.sin(.03),np.cos(.03)]])
        t=np.array([.12,-.02])
        matches=[(points@rot.T+t,points) for _ in range(3)]
        pose,report=motion(matches)
        np.testing.assert_allclose(pose[:2,3],t,atol=1e-6)
        np.testing.assert_allclose(pose[:2,:2],rot,atol=1e-6)
        self.assertIsNone(motion(matches[:1])[0])
        self.assertIsNone(motion([])[0])

    def test_external_coverage(self):
        T = np.array([[0,2],[100000000,4],[200000000,8]],dtype='f8')
        row=integrate(T,10000000,300000000)
        self.assertEqual(row['samples'],2)
        self.assertAlmostEqual(row['value'],.6)
        self.assertAlmostEqual(row['span_s'],.1)
        self.assertIsNone(integrate(T,0,50000000))
        with self.assertRaises(ValueError):
            integrate(T[::-1],0,300000000)

    def test_target_pixel_center(self):
        x,y=np.array([100,543,855]),np.array([201,370,617])
        c,s=np.cos(np.deg2rad(21)),np.sin(np.deg2rad(21))
        f=640/np.tan(np.deg2rad(55))
        z=6/(s+c*(y+.5-360)/f)
        a,b,h=ground_points(z,y,x).T
        np.testing.assert_allclose(h,0,atol=1e-10)
        np.testing.assert_allclose(640-f*b/(c*(a+8)+6*s),x+.5)

    def test_motion_and_signed_edge(self):
        img=torch.zeros(4,3,6,8)
        img[:,:,:,4:]=.5
        y,x=torch.meshgrid(torch.arange(6),torch.arange(8),indexing='ij')
        grid=torch.stack([(x+.5)/4-1,(y+.5)/3-1],-1).expand(4,-1,-1,-1)
        mask=torch.ones(4,6,8,dtype=torch.bool)
        m=mask.byte()
        counts,prev=measures(img,img,grid,mask,m,~mask,~mask,m*3,None)
        self.assertEqual(ratios(counts)['signed'],1)
        self.assertEqual(ratios(counts)['motion'],0)
        counts,_=measures(1-img,img,grid,mask,m,~mask,~mask,m*3,prev)
        self.assertEqual(ratios(counts)['signed'],-1)
        self.assertEqual(counts['valid'],4*6*8)
        self.assertGreater(ratios(counts)['motion'],0)
