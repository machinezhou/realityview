import unittest
import numpy as np
import torch

from side.dataset import replay_blocks, check_route
from side.train_side import scores, rate, selection
from diagnostics.appearance import neighbors, compare, project
from diagnostics.side_motion import regions


class SideTest(unittest.TestCase):
    def test_motion_drops_unknown_history_ego_and_static_instances(self):
        attrs = np.zeros((1,6,4),dtype='u1')
        attrs[0,:,3] = [3,3,3,3,1,0]
        data = dict(attributes=attrs,semantic=np.array([[1,2,2,7,2,0]]),
                    instance=np.array([[0,1,3,60000,4,0]]))
        masks = regions(data)
        np.testing.assert_equal(masks['valid'], [[True,True,True,True,False,False]])
        np.testing.assert_equal(masks['parked'], [[False,False,True,False,False,False]])
        np.testing.assert_equal(masks['road'], [[True,False,False,False,False,False]])

    def test_partial_overlap_and_blind_sites(self):
        p = np.column_stack([np.arange(20),np.zeros(20)])
        with self.assertRaises(ValueError):
            check_route('Town03',p,[p+[16,0]])
        self.assertLess(check_route('Town03',p,[p+[17,0]]),.3)
        with self.assertRaises(ValueError):
            check_route('Town04',p+[280,-210],[])
        for town in ('Town05','Town10HD'):
            with self.assertRaises(ValueError):
                check_route(town,p,[])

    def test_family_order(self):
        records = {str(i):dict(route=i%320) for i in range(400)}
        clips = [dict(name=k,split='train') for k in records]+[dict(name='held',split='validation')]
        blocks = replay_blocks(clips,records)
        self.assertEqual(blocks,replay_blocks(clips,records))
        self.assertEqual({k for block in blocks for k in block},set(records))
        for block in blocks:
            self.assertEqual(len(block),80)
            self.assertEqual(len({records[k]['route'] for k in block}),64)

    def test_error_includes_silhouette_but_not_unrelated_background(self):
        gt = torch.zeros((1,4,5,3))
        mask = torch.zeros((1,4,5),dtype=torch.bool)
        mask[:,1:3,1:3] = True
        gt[mask] = 100
        pred = gt.clone()
        pred[:,:,4] = 150
        v = scores(pred,gt,mask).tolist()
        self.assertEqual(v[0]+v[2]+v[6],0)
        self.assertEqual(v[1],4)
        self.assertEqual(v[4]+v[8],800)
        u = scores(255-gt,gt,mask).tolist()
        self.assertEqual(u[4]+u[8],-800)
        self.assertEqual(u[2]+u[6],1600)

    def test_rate_and_score(self):
        self.assertAlmostEqual(rate(1),2e-5)
        self.assertAlmostEqual(rate(15000),4e-6)
        self.assertEqual(selection(dict(validation=dict(mae=13.,gradient=3.),
                                       side=dict(mae=23.,gradient=6.))),(16.,29.))

    def test_projection_and_pairs(self):
        xy,valid = project(['front',0,0,0,0],np.array([[1,0,0],[1,-1,0],[-1,0,0]]))
        np.testing.assert_allclose(xy[:2],[[319.5,319.5],[479.5,319.5]])
        np.testing.assert_equal(valid,[True,True,False])
        keys = [[0,3,0,60,6],[0,3,0,60,12],[0,3,1,60,18],[1,4,0,60,18]]
        self.assertEqual(neighbors(keys).tolist(),[[0,1]])
        a = np.repeat(np.array([0,50,100,110],float)[:,None],3,1)
        values = compare(keys,dict(held=a,pred=255-a))
        self.assertEqual(values['samples']['pred']['aligned'],-50)
        self.assertEqual(values['samples']['held']['aligned'],50)


if __name__=='__main__':
    unittest.main()
