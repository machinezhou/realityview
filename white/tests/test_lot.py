import unittest

import numpy as np

from diagnostics.lot_review import dominant_code, edges, statistics


class LotTests(unittest.TestCase):
    def test_background_and_ambiguous_labels_are_rejected(self):
        labels = np.array([[0,12,12,999],[0,0,0,999]],dtype='u2')
        with self.assertRaises(ValueError):
            dominant_code(labels,np.ones_like(labels,bool))
        with self.assertRaises(ValueError):
            dominant_code(labels,labels==0)
        self.assertEqual(dominant_code(labels,np.array([[1,1,1,0],[0,0,0,0]],bool)),12)

    def test_internal_edge_direction_in_both_axes(self):
        rgb = np.zeros((2,3,3),'u1')
        rgb[1,0] = 60
        rgb[:,2] = 200
        mask = np.array([[1,1,0],[1,1,0]],bool)
        self.assertEqual(edges(rgb,rgb,mask),(120.,120.))
        self.assertEqual(edges(rgb,255-rgb,mask),(120.,-120.))
        self.assertEqual(edges(rgb,rgb,np.zeros_like(mask)),(0.,0.))

    def test_missing_and_pixel_weighted_samples(self):
        a = dict(intersection=2,union=3,count=3,error=30,aligned=1,energy=3,
                 warp_error=0,valid=0,gt_delta=0,pred_delta=0,outside_delta=0,outside=4)
        s = statistics([a,dict(a,count=1,error=0,intersection=0,union=1)])
        self.assertEqual(s['rgb'],7.5)
        self.assertEqual(s['proxy_iou'],.5)
        self.assertIsNone(s['motion'])
        self.assertIsNone(statistics([])['rgb'])
