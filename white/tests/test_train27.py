"""No weight or GPU required. Check the unchanged loss interface and selection protocol."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch'),'white_fit')
class Train(unittest.TestCase):
    def test_auxiliary_validity(self):
        import torch
        from expand.objective import mask_aux
        sem=torch.tensor([[[14,14,14,12,13,18,19,15,16,1]]],dtype=torch.uint8)
        ids=torch.tensor([[[1,0,2,3,2,2,2,2,3,0]]],dtype=torch.uint8)
        hidden=torch.zeros_like(ids,dtype=torch.bool)
        hidden[:,:,7:9]=True
        a=torch.randn(1,9,1,10,requires_grad=True)
        result,cars=mask_aux(a,ids,sem,hidden)
        self.assertEqual(cars.flatten().tolist(),[1,0,2,0,0,0,0,2,3,0])
        result.sum().backward()
        self.assertEqual(a.grad[0,0,0].tolist(),[1,0,1,0,0,0,0,1,1,1])
        self.assertEqual(a.grad[0,4,0].tolist(),[1,1,1,0,0,0,0,0,0,1])
        self.assertTrue((a.grad[0,8,0]==1).all())

    def test_schedule(self):
        from expand.objective import rate,STEPS,ROUNDS,START
        self.assertEqual(START,115000)
        self.assertAlmostEqual(rate(1),.00002,places=12)
        self.assertAlmostEqual(rate(STEPS*ROUNDS),.000004,places=12)
        self.assertGreater(rate(STEPS),rate(STEPS*3))
        with self.assertRaises(AssertionError):
            rate(STEPS*ROUNDS+1)

    def test_selection(self):
        from expand.selection import classify,choose
        def key(x,y,category='sedan'):
            return classify(dict(category=category,bottom=[x,y,0.]))
        self.assertEqual([key(0,-3),key(7,0),key(20,0),key(1,0,'pedestrian'),key(9,4)],[1,2,3,4,0])
        bad=dict(eligible=False,score=0,epoch=18)
        self.assertIsNone(choose([bad]))
        good=dict(eligible=True,score=13,epoch=17)
        self.assertEqual(choose([bad,good,dict(good,epoch=19)]),good)

    def test_sampler(self):
        from expand.train import Sampler
        sampler=Sampler([[0,1],[4,5]])
        self.assertEqual(list(sampler),[0,1])
        sampler.index=1
        self.assertEqual(list(sampler),[4,5])
