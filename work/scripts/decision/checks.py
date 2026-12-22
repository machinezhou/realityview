"""Deterministic physical counterexamples. No route, label or saved prediction."""
import os
os.environ["ARM"] = "test"
import unittest
import numpy as np
from height import refine
from upper import validated_factor
from local import accepts, propagate
from timing import select
from history import clear_front, winner, resolve, shortlist, assess
from evidence import viewpoints, compare, observation, PIX


class Geometry(unittest.TestCase):
    @staticmethod
    def sheet(lift=0., slope=0., noise=0.):
        y,x = np.mgrid[-9:10,-9:10]
        p = np.stack((3+y*.04, x*.035, lift+slope*y*.04-.85),axis=-1)
        d = np.linalg.norm(p,axis=-1)
        rays = (p/d[...,None])[None].astype("f")
        r = d[None].astype("f")
        noisy = r*(1+noise)
        out,why = refine(noisy,rays,np.array([.85],"f"))
        return out[0,9,9],why[0,9,9],noisy[0,9,9],r[0,9,9]

    def test_flat_is_not_same_height(self):
        for h in (-.10,.10):
            d,flag,raw,_ = self.sheet(lift=h)
            self.assertEqual(d,raw)
            self.assertEqual(flag,2)

    def test_slope_survives(self):
        d,flag,raw,_ = self.sheet(slope=.1,noise=.01)
        self.assertEqual(d,raw)
        self.assertNotEqual(flag,3)

    def test_flat_close_surface_uses_datum(self):
        d,flag,raw,true = self.sheet(noise=.015)
        self.assertEqual(flag,3)
        self.assertAlmostEqual(float(d),float(true),places=5)
        self.assertNotEqual(d,raw)

    def test_held_out_scale(self):
        a = np.full(60,np.log(1.08))
        self.assertEqual(validated_factor(a,-a),1.)
        self.assertEqual(validated_factor(a,a[:20]),1.)
        self.assertAlmostEqual(validated_factor(a,a),1.08)

    def test_no_repeated_view_votes(self):
        cams = np.tile(np.eye(4),(8,4,1,1))
        cams[3:,0,0,3] = .2
        self.assertEqual(len(viewpoints(cams,[1,3,5,7])),1)

    def test_stronger_far_cluster_needs_front_refutation(self):
        v = (0.,3.,0,5,3,0,14)
        self.assertFalse(winner(8.,15.,v,False,True,False))
        self.assertFalse(winner(8.,15.,v,True,False,False))
        self.assertTrue(winner(8.,15.,v,True,True,False))
        self.assertTrue(winner(15.,8.,v,False,False,False))
        self.assertFalse(winner(15.,8.,(0.,3.,0,5,0,1,14),True,True,False))

    def test_inconclusive_clusters_abstain(self):
        z = np.array([8.,8.1,15.])
        best = resolve(np.array([0,0,0]),np.array([4.,4.,3.8]),z,np.array([.1,.2,.1]),1)
        self.assertEqual(best[0],-1)

    def test_no_multi_count_and_occlusion(self):
        cams = np.tile(np.eye(4),(9,4,1,1))
        cams[:,:,0,3] = 2
        raw = np.zeros((9,4*PIX,3),"B")
        dist = np.zeros((9,4*PIX),"f")
        v = np.array([0.,0.,1.])
        x = v*10
        for d in (0.,4.):
            dist[0].fill(d)
            self.assertEqual(observation(0,0,x,v,raw[0,0],cams,dist,raw),(0.,0.,False))
        dist[0].fill(18)
        self.assertTrue(clear_front(x,0,cams[0],dist[0]))
        dist[0,PIX:2*PIX].fill(np.sqrt(104))
        self.assertFalse(clear_front(x,0,cams[0],dist[0]))
        dist[:].fill(np.sqrt(104))
        votes = compare(8,np.array([2,4,6]),np.zeros(3),v,10.,10.,raw[0,0],raw[0,0],cams,dist,raw)
        self.assertEqual(votes[2:4],(3,3))
        a = compare(8,np.array([2,4,6]),np.zeros(3),v,10.,10.,raw[0,0],raw[0,0],cams,dist,raw,2,6)
        self.assertEqual(a[2:4],(1,1))
        keys = np.array([0],np.int32)
        why = select(8,keys,np.array([10.]),np.array([20.]),v[None],np.zeros((4,3)),
                     cams,np.array([2,4,6]),dist,raw)
        self.assertEqual(why[0],3)
        why = select(8,keys,np.array([20.]),np.array([10.]),v[None],np.zeros((4,3)),
                     cams,np.array([2,4,6]),dist,raw)
        self.assertEqual(why[0],2)

    def test_unsupported_local_point_cannot_move(self):
        k = 10*768+10
        field = np.full(20*768,10.,"f")
        delta = np.zeros_like(field)
        delta[k-5:k+6] = .05
        delta[k] = 0
        proposed = np.zeros_like(field)
        v = np.tile([0.,0.,1.],(len(field),1))
        raw = np.zeros((1,len(field),3),"B")
        def apply():
            return propagate(0,np.array([k]),field,delta,proposed,v,np.zeros((4,3)),
                             np.zeros((1,4,4,4)),np.empty(0,"i"),field[None],raw)
        out, why = apply()
        self.assertEqual(why[0],2)
        np.testing.assert_array_equal(out,field)
        proposed[k] = 9.
        self.assertEqual(apply()[1][0],1)
        self.assertFalse(accepts((.5,2.,1,4,0,1,12)))

    def test_history_allows_both_directions_to_compete(self):
        z = np.array([[8.,8.,8.,24.,24.,24.]],"f")
        lag = np.array([1,5,10,15,20,25],"i")
        raw = np.zeros((26,1,3),"B")
        grid = np.array([[0.,0.,1.]])
        hits = shortlist(25,np.array([0]),lag,z,np.zeros_like(z,dtype="i"),np.zeros_like(z),
                         np.array([15.]),np.array([0.]),grid,np.zeros(3),0.,np.zeros((640,640),"B"),raw)
        self.assertEqual(hits.sum(),6)
        # Empty witness set exercises the same compiled assessment path.
        dest = assess(25,np.array([0],"i"),np.array([5],"B"),np.array([8.],"f"),np.array([0],"i"),
                      np.array([15.],"f"),np.zeros(1,"B"),np.zeros(1,"i"),raw[0],grid,np.zeros(3),
                      0.,np.zeros((26,5,4,4)),np.empty(0,"i"),np.zeros((26,1),"f"),raw)
        self.assertEqual(dest[0],0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
