"""Budget, pose and grouping of the five post-pilot cohorts."""
from collections import Counter
import importlib.util
import unittest
import numpy as np

@unittest.skipUnless(importlib.util.find_spec('moderngl'),'white11')
class Batches(unittest.TestCase):
    def test_quotas_and_groups(self):
        from expand.queue27 import requests,FIRST,TOTAL
        slots=[t for g in requests() for t in g]
        self.assertEqual(len(slots),len({s['slot'] for s in slots}))
        self.assertGreaterEqual(sum(FIRST.values())+len(slots),.7*sum(TOTAL.values()))
        counts=Counter(FIRST)
        for row in slots:
            counts[row['kind']]+=1+int('variant' in row)
        self.assertEqual(counts,TOTAL)

    def test_action_follows_heading(self):
        from expand.queue27 import requests
        from expand.plan import pattern
        for batch in requests():
            for row in batch:
                if 'layout' not in row:
                    continue
                names,poses=pattern(row['kind'],row['index'],1,13.25,row['layout'])
                velocity=np.diff(poses[:,1,:2],axis=0)
                angle=np.deg2rad(poses[:-1,1,2])
                axes=np.stack([np.cos(angle),np.sin(angle)],axis=1)
                speed=np.sum(velocity*axes,axis=1)
                self.assertTrue(np.all(speed>=-1.e-8))
                np.testing.assert_allclose(velocity,speed[:,None]*axes,atol=1.e-8)

    def test_far_sampling(self):
        from expand.queue27 import requests
        counts=Counter()
        for batch in requests():
            for task in batch:
                if task['kind']=='far':
                    a,b=task['layout']['cells']
                    self.assertNotEqual(a[0],b[0])
                    counts.update([a,b])
        self.assertEqual(len(counts),24)
        self.assertGreaterEqual(min(counts.values()),5)


@unittest.skipUnless(importlib.util.find_spec('moderngl'),'white11')
class Balance(unittest.TestCase):
    def test_missing_bins_first(self):
        from expand.adjust import allocate
        b=np.full((3,4,8,2),500,dtype=int)
        for cell in [(2,2,6),(0,2,3),(1,0,4),(1,1,0),(2,1,2)]:
            b[cell]=0
        tasks=[dict(kind=kind,split='train',layout={'type':layout}) for kind,layout in
               [('far','distant'),('traffic','none'),('parking','park'),('change','cross')]]
        allocate(b,tasks)
        self.assertEqual(tasks[0]['layout']['cells'],[[-1,225],[1,90]])
        self.assertEqual(tasks[1]['layout']['type'],'follow')
        self.assertEqual(tasks[2]['preferred_sign'],1)
        self.assertEqual(tasks[3]['layout']['yaw'],-180)

    def test_narrow_road_fallback(self):
        from expand.plan import pattern,separated,footprint
        for side in (-1,1):
            for mode,kind in [('merge','change'),('convoy','far')]:
                _,p=pattern(kind,16,side,11.45,dict(type=mode))
                self.assertTrue(separated(*footprint(p,[[4.8,2.2],[5.05,2.2],[5.6,2.2]])))
                if mode=='merge':
                    self.assertAlmostEqual(p[0,1,1],side*3.3)
                    self.assertAlmostEqual(p[-1,1,1],0.)
                    self.assertGreater(np.ptp(p[:,1,2]),20.)
                else:
                    self.assertTrue((p[:,2,0]-p[:,0,0]>20).all())
                    self.assertTrue((p[:,1,0]-p[:,0,0]<20).all())
