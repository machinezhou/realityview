"""Synthetic occlusion, transport and identity tests. No clip-specific values."""
import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class Reprojection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import background_visibility
        import bearing_recall
        import history_visibility
        import static_recall
        import temporal
        cls.t = torch
        cls.background = background_visibility
        cls.bearing = bearing_recall
        cls.history = history_visibility
        cls.static = static_recall
        cls.temporal = temporal

    def test_unmapped_foreground_in_bilinear_support(self):
        source = self.t.zeros(1,1,2,64,64)
        source[0,0,:,32,32] = self.t.tensor([1.,0.])  # a closer road is not an actor
        query = self.t.zeros(1,1,1,1,1,2)
        self.assertFalse(self.background.actor_footprint(source,query).item())
        source[0,0,:,40,40] = self.t.tensor([4.,9.])
        self.assertTrue(self.background.actor_footprint(source,query).item())
        source[0,0,:,40,40] = self.t.tensor([4.,1024.])
        self.assertFalse(self.background.actor_footprint(source,query).item())

    def test_frame_indices_are_not_tracks(self):
        ids = self.t.tensor([0,1,2,1024,0])
        depth = self.t.tensor([1.,1.,1.,1.,0.])
        fleet = [{"track":7},{"track":9}]
        a,b = (self.history.identities(ids,depth,cars) for cars in (fleet,fleet[::-1]))
        self.assertEqual(a[1],b[2])
        self.assertNotEqual(a[1],b[1])
        self.assertNotEqual(a[0],a[-1])
        self.assertEqual(a[3],b[3])
        with self.assertRaises(ValueError):
            self.history.identities(ids,depth,fleet[:1]*2)

    def test_motion_hits_other_instance_at_one_tap(self):
        t = self.t
        obj = self.history.HistoryGenerator.__new__(self.history.HistoryGenerator)
        t.nn.Module.__init__(obj)
        obj.history_xy = t.tensor([[[[-.5,.5]],[[0.,0.]]]])
        prev = t.tensor([[[[2.,100.]]]])
        valid = t.ones(1,8,16,dtype=t.bool)
        offset = t.zeros(1,2,8,16)
        offset[:,0,4,4] = .5
        def warp(keys):
            obj._cursor,obj.mixed = 0,[]
            obj.previous = t.tensor([[0,1]])
            obj._keys = [t.tensor([keys])]
            return obj.warp_history(prev,offset,valid)
        self.assertEqual(warp([0,1]).tolist(),[[[[1.,100.]]]])
        self.assertEqual(warp([1,0]).tolist(),[[[[50.,0.]]]])
        valid.fill_(False)
        self.assertEqual(warp([1,1]).abs().sum(),0)

    def test_previous_surface_must_agree_in_id_and_range(self):
        t = self.t
        rig = t.zeros(1,4)
        point = t.tensor([[8.,0.,0.]])
        ids = t.tensor([0])
        src = t.full((1,2,10,10),0.)
        src[:,0] = 3
        src[:,1] = 2
        self.assertTrue(self.static.hidden(point,ids,src,rig)[0].item())
        shot = self.static.Shot(np.eye(4),src,None,None,t.ones(1,1,10,10),1)
        def match():
            return self.static.recover(point,ids,np.eye(4),shot,rig)[1].item()
        self.assertFalse(match())
        src[:,1] = 0
        self.assertFalse(match())
        src[:,0] = 8
        self.assertTrue(match())
        shot.clear.zero_()
        self.assertFalse(match())

    def test_bearing_identity(self):
        t = self.t
        grid,front = self.bearing.bearing_grid(self.temporal.target_rays(8),t.eye(3))
        y,x = t.meshgrid(t.arange(90),t.arange(160),indexing="ij")
        desired = t.stack([(x+.5)/80-1,(y+.5)/45-1],-1)
        t.testing.assert_close(grid[0],desired,atol=1.e-6,rtol=0)
        self.assertTrue(front.all())

    def test_parallax_depends_on_sight_line(self):
        rays = self.t.tensor([[[1.,0.]],[[0.,1.]],[[0.,0.]]])
        now = np.eye(4)
        self.assertTrue(self.bearing.small_parallax(rays,now,now).all())
        now[0,3] = 10
        self.assertEqual(self.bearing.small_parallax(rays,now,np.eye(4)).tolist(),[[True,False]])
        now[0,3] = -70
        self.assertFalse(self.bearing.small_parallax(rays,now,np.eye(4)).any())

    def test_past_view_parallax_and_yaw(self):
        rig = self.t.tensor([[1.,0.,1.,0.],[0.,-1.,1.,-90.]])
        point = self.t.tensor([[6.,0.,1.],[0.,6.,1.]])
        grid,distance,front = self.static.project(point,rig)
        for i in range(2):
            self.assertLess(float(grid[i,i].abs().max()),1e-6)
            self.assertTrue(front[i,i])
            self.assertEqual(distance[i,i],5.)

    def test_road_proximity_rotates_with_actor_and_leaves_wall_alone(self):
        car = dict(size=[4,2,2],bottom=[2,0,0],rotation=[[0,-1,0],[1,0,0],[0,0,1]])
        pts = self.t.tensor([[2.,2,0],[4,0,0],[2,4,0],[2,0,0]])
        confidence = self.bearing.road_confidence(pts,self.t.tensor([0,0,0,1024]),[car])
        self.assertEqual(confidence.tolist(),[0,.5,1,1])

    def test_time_discontinuity(self):
        obj = self.history.HistoryGenerator.__new__(self.history.HistoryGenerator)
        obj.reset()
        with self.assertRaisesRegex(ValueError,"Discontinuous"):
            obj.forward([None,[0,0]],source=None,snapshots=[{"ns":0},{"ns":300_000_000}])
