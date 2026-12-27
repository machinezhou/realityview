"""Coverage and contrast are different checks, neither uses model predictions as targets."""
import importlib.util
import unittest

import numpy as np

from diagnostics.detail27 import detail,summarize


class Details(unittest.TestCase):
    def test_inside_only_and_signed_half_contrast(self):
        def rgb(vals):
            return np.repeat(np.array(vals,dtype='u1')[None,:,None],3,axis=2)
        truth=rgb([255,0,100,80,0,255])
        mask=np.array([[False,True,True,True,True,False]])
        a=rgb([255,0,49,50,10,255])
        b=rgb([255,0,50,50,90,255])
        self.assertEqual(detail([truth,a,b],mask),[4,2,1,1])
        self.assertEqual(detail([truth,truth,truth],~mask),[2,0,0,0])
        self.assertEqual(detail([truth,truth,truth],mask&False),[0,0,0,0])
        images=[v.transpose(1,0,2) for v in [truth,a,truth]]
        self.assertEqual(detail(images,mask.T),[4,2,1,2])

    def test_equal_weight_counts_and_empty_sample(self):
        rows=[dict(name='x',counts=row) for row in [[7,2,2,1],[5,0,0,0],[9,3,1,3]]]
        self.assertEqual(summarize(rows),dict(observations=3,clips=1,common=21,strong=5,
            parent=3,continued=4,per_frame_better=1,per_frame_worse=1))
        self.assertEqual(summarize([]),dict(observations=0))

    @unittest.skipUnless(importlib.util.find_spec('moderngl'),'white11')
    def test_sampling_does_not_open_clip_name_as_file(self):
        from diagnostics.support27 import sample_index
        self.assertEqual(sample_index('avenue'),98)
