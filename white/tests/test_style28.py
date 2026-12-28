"""Small offline checks for the fixed clip diagnostics, no model execution or downloads."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("torch"),"style28")
class FrozenReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys,"path",[str(Path(__file__).resolve().parents[1]/"diagnostics"),*sys.path]):
            import style28
            import style28_review
            import projection28
            import projection28_review
        cls.render=style28
        cls.review=style28_review
        cls.proj=projection28
        cls.ev=projection28_review

    def test_timeline_rejects_wrong_half_and_skipped_frame(self):
        fields=dict(width=1280,height=720,duration="10.00")
        times=[dict(best_effort_timestamp_time=str(i/10)) for i in range(100)]
        data=dict(streams=[fields],frames=times)
        with patch.object(self.render,"sha",return_value="sample"),patch.object(
                self.render.subprocess,"check_output",side_effect=lambda args:json.dumps(data)):
            self.assertEqual(self.render.probe("local",(1280,720))["pts_s"][-1],9.9)
            with self.assertRaises(ValueError):
                self.render.probe("local",(2560,720))
            data["frames"][43]=data["frames"][44]
            with self.assertRaises(ValueError):
                self.render.probe("local",(1280,720))

    def test_comparisons_coverage(self):
        keys=[k for group in self.review.GROUPS.values() for k in group if k!="input"]
        self.assertCountEqual(keys,self.render.CANDIDATES)
        self.assertTrue(all(group[0]=="input" for group in self.review.GROUPS.values()))
        self.assertEqual(len(set(self.render.DRIVE.values())),4)
        self.assertEqual(len(keys),6)

    def test_lamp_regions_use_red_channel(self):
        a=np.zeros((720,1280,3),dtype="u1")
        a[524:529,602:614,0]=120
        a[524:529,666:678,0]=80
        a[529:546,:,2]=200
        np.testing.assert_equal(self.review.lamp(a),[100,0,0])

    def test_right_camera_optical_axis(self):
        pose=np.array([[0,-1,0,.65],[1,0,0,1.14],[0,0,1,1.15],[0,0,0,1]])
        rig=dict(sensors={"rightforward":[pose,{}]},base=[0,0,0])
        uv,z=self.proj.project(np.array([[.65,3.14,1.15],[2.65,3.14,1.15]]),rig)
        np.testing.assert_allclose(uv,[[319.5,319.5],[159.5,319.5]])
        np.testing.assert_allclose(z,[2,np.sqrt(8)])

    def test_intersection_chooses_nearest_positive_face(self):
        u,v,z=1164,388,10.
        angle=np.radians(21)
        down=(v+.5-360)*np.tan(np.radians(55))/640
        aim=np.array([np.cos(angle)-down*np.sin(angle),(640-u-.5)*np.tan(np.radians(55))/640,
                      -np.sin(angle)-down*np.cos(angle)])*z+[-8,0,6]
        origin=np.array([.65,-1.14,1.15])
        unit=(aim-origin)/np.linalg.norm(aim-origin)
        triangle=np.array([[-1.,0,-1],[1.,0,-1],[0.,0,1]])
        vertices=np.concatenate([origin+d*unit+triangle for d in (-1,4,2)])
        wall,near=self.ev.ray_distances(z,u,v,vertices)
        self.assertAlmostEqual(near,2)
        self.assertAlmostEqual(wall,np.linalg.norm(aim-origin))
