"""Synthetic camera, sync and checkpoint checks. Does not access real data."""
import unittest

import numpy as np
import torch

from diagnostics.real24_camera import Camera,ORDER,synced
from diagnostics.real24_infer import calibrated_model
from generator import Generator


class RealInput(unittest.TestCase):
    def test_lens(self):
        right_down_forward = np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
        K = np.array([[300.,0.,600.],[0.,305.,450.],[0.,0.,1.]])
        camera = Camera('front',K,np.zeros(4),right_down_forward,np.array([2.,0.,1.]),1200,900)
        uv,valid = camera.project(np.array([[1,0,0],[1,-1,0],[1,0,-1],[-1,0,0]]))
        np.testing.assert_array_equal(valid,[True,True,True,False])
        np.testing.assert_allclose(uv[:3],[[600,450],[600+300*np.pi/4,450],
                                           [600,450+305*np.pi/4]],atol=1e-4)
        _,support,report = camera.lookup()
        self.assertFalse(support[0,0])
        self.assertTrue(support[320,320])
        self.assertLess(report['max_ray_error'],1e-5)
        with self.assertRaises(ValueError):
            Camera('rear',K,np.zeros(4),right_down_forward,np.array([2.,0.,1.]),1200,900)

    def test_never_substitute_later_frame(self):
        frames = {k:[0,100000000,200000000,300000000] for k in ORDER}
        frames['right'][1]+=1
        self.assertEqual(list(synced(frames)),[(0,True),(200000000,True),(300000000,False)])
        frames['left'].append(0)
        with self.assertRaises(ValueError):
            list(synced(frames))

    @torch.no_grad()
    def test_calibration_and_support(self):
        rig = [(n,0.,0.,1.,a) for n,a in zip(ORDER,[0.,180.,-90.,90.])]
        old = Generator(rig,width=32)
        state = old.state_dict()
        state['surround.rays'] = torch.zeros_like(old.surround.rays)
        state['angular_grid'] = torch.zeros_like(old.angular_grid)
        rig[0]=('front',2.,0.,1.,0.)
        valid = torch.ones((4,640,640),dtype=torch.bool)
        valid[2]=False
        net = calibrated_model(rig,valid,state,width=32,fixed=True)
        self.assertEqual(float(net.surround.rig[0,0]),2.)
        self.assertTrue(net.angular_grid.abs().any())
        self.assertFalse(net.directions[3200:4800].any())
        self.assertTrue(all(not p.requires_grad for p in net.parameters()))
        s=net.surround
        s.query(torch.zeros(1,128,90,160))
        self.assertFalse(s.delta.any())
        for rays,shape in [(None,(90,160)),(net.fine_rays,(180,320))]:
            _,mask=s.project_depth(torch.full((1,4,*shape),10.),rays)
            self.assertFalse(mask[:,2].any())
            self.assertTrue(mask[:,0].any())
        state.pop('gate.weight')
        with self.assertRaises(RuntimeError):
            calibrated_model(rig,valid,state,width=32)
