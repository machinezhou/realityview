"""Small deterministic geometry regressions without actor or scene labels."""
import unittest
import numpy as np
from scipy.spatial import cKDTree
from env_shift import (ANCHORED,UNKNOWN,TRANSLATING,evidence,classify,protection)
from env_shift_project import resolve,foreground
from env_motion import OFFSET,expand


def decide(p,previous):
    e = evidence(p,[cKDTree(q) for q in previous])
    return resolve(np.array([classify(e)]),e[None])[0]


class DisplacementTest(unittest.TestCase):
    def setUp(self):
        y,z = np.meshgrid(np.linspace(-.8,.8,8),np.linspace(.4,3.6,10))
        self.p = np.stack([np.full(y.size,4.),y.ravel(),z.ravel()],axis=1)

    def test_jump_with_stationary_surroundings(self):
        # At one time a portion of an otherwise anchored wall moves in depth.
        earlier = self.p.copy()
        earlier[:16,0] += .56
        self.assertEqual(decide(self.p,[earlier]*3),ANCHORED)

    def test_translation(self):
        previous = [self.p-[1.35*k,0,0] for k in (1,2,3)]
        self.assertEqual(decide(self.p,previous),TRANSLATING)

    def test_no_history_or_insufficient_points(self):
        self.assertEqual(decide(self.p,[]),UNKNOWN)
        self.assertEqual(decide(self.p[:3],[self.p]*3),UNKNOWN)

    def test_pedestrian_extent_and_conflicting_fits_retain_margin(self):
        person = self.p.copy()
        person[:,2] *= .5
        self.assertEqual(decide(person,[person]*3),UNKNOWN)
        conflict = np.array([[70,.61,.83,.77,.90,.3,.1,3.,3.6]])
        self.assertEqual(resolve(np.array([TRANSLATING]),conflict)[0],UNKNOWN)

    def test_uncertain_disappearance(self):
        # No credible stationary support or common motion across the three times.
        prior = [self.p+[delta,0,0] for delta in (8.,-9.,7.)]
        self.assertEqual(decide(self.p,prior),UNKNOWN)

    def test_overlap_and_physical_surface(self):
        grid = np.zeros((2*OFFSET,2*OFFSET),bool)
        keys = np.ravel_multi_index(([300,305,330],[301,301,311]),grid.shape)
        state = np.array([TRANSLATING,ANCHORED,UNKNOWN])
        mask = protection(keys,state)
        grid.flat[keys[state!=ANCHORED]] = True
        self.assertTrue((mask>=expand(grid)).all())
        self.assertTrue(mask.flat[keys].all())
        compact = protection(keys[1:2],state[1:2])
        self.assertEqual(int(compact.sum()),9)

    def test_nearer_observation_blocks_reuse(self):
        obs = np.array([[52.,30.,9.],[52.,30.,5.],[53.,30.,8.]],'f')
        projected = np.array([52,53])+832*30
        np.testing.assert_array_equal(foreground(obs,projected,np.array([9.,8.],'f')),[True,False])


if __name__=='__main__':
    unittest.main()
