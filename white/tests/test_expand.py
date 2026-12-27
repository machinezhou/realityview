"""Expansion protocol invariants, including missing-class supervision and temporal isolation."""
from collections import Counter
import importlib.util
import unittest

import numpy as np

TORCH=bool(importlib.util.find_spec('torch'))
GL=bool(importlib.util.find_spec('moderngl'))


@unittest.skipUnless(GL,'white11')
class Routes(unittest.TestCase):
    def test_split_and_budget(self):
        from expand.plan import TOTAL,FIRST,HELD
        self.assertEqual([sum(d.values()) for d in (TOTAL,FIRST,HELD)],[520,40,10])
        self.assertEqual(sum(FIRST[k] for k in ['traffic','change','parking']),30)
        self.assertEqual(sum(TOTAL[k] for k in ['traffic','change','parking']),400)

    def test_overlap(self):
        from expand.roads import Registry,track
        r=track(0,0,0,0,12.6)
        seen=Registry([r])
        self.assertFalse(seen.free(r))
        self.assertFalse(seen.free(r+np.array([3.,2.9])))
        self.assertTrue(seen.free(r+np.array([3.,3.1])))
        self.assertTrue(seen.free(r[::-1]))
        self.assertFalse(seen.free(r[::-1],margin=5.))

    def test_clearance(self):
        from expand.plan import footprint,separated
        poses=np.array([[[0,0,0],[0,3.,30]],[[0,0,0],[0,3.,0]]])
        sizes=[[4,2,1.5],[4,2,1.5]]
        self.assertFalse(separated(*footprint(poses,sizes)))
        poses[:,1,1]=4.5
        self.assertTrue(separated(*footprint(poses,sizes)))

    def test_instance_depth_and_category(self):
        from expand.labels import associate
        pose=np.eye(4)[None]
        pose[0,0,3]=10
        rig=dict(sensors=dict(target=[np.eye(4)]),
                 fleet=[dict(category='pedestrian',size=[.5,.5,1.8],base=[0.,0.,-.9])])
        rig['sensors']['target'][0][0,3]=-10
        code=np.zeros((720,1280),'u2')
        code[357:363,637:643]=181
        depth=np.full(code.shape,10000,'u2')
        sem=np.full(code.shape,12,'u1')
        self.assertEqual(associate(sem,code,depth,pose,rig),{181:1})
        self.assertEqual(associate(sem+2,code,depth,pose,rig),{})
        self.assertEqual(associate(sem,code,depth//2,pose,rig),{})

    def test_coverage_counts(self):
        from expand.catalog import analyze,group_coverage
        data=np.array([[0,2,5,0,90,1500,1500,1000],[1,2,5,0,90,1500,1500,999],
                       [2,2,8,0,90,500,500,500],[3,2,21,0,90,110,110,105]])
        result=analyze([data])
        self.assertEqual(result['near_valid'],1)
        self.assertEqual(result['near_common'],1999)
        grid=group_coverage([('A',data),('A',data)])
        self.assertEqual(next(x[-2:] for x in grid if x[:3]==[1,2,2]),[2,1])
        self.assertEqual(next(x[-2:] for x in grid if x[:3]==[1,1,2]),[0,0])


@unittest.skipUnless(TORCH,'white_fit')
class Sequence(unittest.TestCase):
    def test_exact_mixed_epoch(self):
        from expand.windows import order,frame_indices
        specs=[{'map':k} for k in ['Town04','Town03','Town03','Town04']]
        pairs={1:(1,2),2:(1,2)}
        for epoch in range(1,6):
            ids=order(specs,epoch)
            self.assertEqual(ids,order(specs,epoch))
            self.assertNotEqual(ids,order(specs,epoch+1))
            towns=[specs[i%100//25]['map'] for i in ids]
            self.assertEqual(sum(a!=b for a,b in zip(towns,towns[1:])),1)
            seen=Counter(row for idx in ids for row in frame_indices(idx,100,pairs)[1])
            self.assertEqual(len(seen),400)
            self.assertEqual(set(seen.values()),{1})


if __name__=='__main__':
    unittest.main()
