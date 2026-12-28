"""Test competing geometric motions, background isolation and conservative fallback."""
import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"),"white_fit")
class Correspondence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import motion_visibility
        from diagnostics import corr32_pair,corr32_spread,corr32_mass
        cls.t = torch
        cls.m = motion_visibility
        cls.pair = corr32_pair
        cls.spread = corr32_spread
        cls.mass = corr32_mass

    def setup_scene(self):
        t = self.t
        self.rig = t.zeros((1,4))
        self.rays,self.disk = self.m.source_rays(self.rig,65)
        actor = dict(track=613,size=[2.,3.,3.],rotation=np.eye(3).tolist(),bottom=[4.,0.,-1.5])
        self.now = dict(actors=[actor],ego=np.eye(4))
        pose = np.eye(4)
        pose[1,3] = 1.5
        self.old = dict(actors=[actor],ego=pose)
        self.bound = self.m.volumes(self.now,self.rig,self.rays,self.disk)
        self.src = t.full((1,2,65,65),10.)
        self.src[:,1] = 2048
        self.prior = self.src.clone()
        self.texture = t.arange(65).float()[None,None,None,:].expand(1,3,65,65)*3

    def check(self,image,depth=None,bank=True):
        prior = [(self.texture,self.prior,self.old)] if bank else []
        return self.m.moving_surface(image,self.src if depth is None else depth,self.now,
                                     self.rig,self.rays,self.bound,prior)

    def test_track_not_list_position(self):
        self.setup_scene()
        other = dict(self.now["actors"][0],track=1024,bottom=[20,10,0])
        self.old["actors"] = [other,*self.old["actors"]]
        self.now["actors"] = [*self.now["actors"],other]
        mats = self.m.track_motion(self.now,self.old,self.rig)
        self.t.testing.assert_close(mats[1],self.t.eye(4))
        self.t.testing.assert_close(mats[0,:3,3],self.t.tensor([0.,-1.5,0.]))

    def test_motion_competes_with_static_parallax(self):
        self.setup_scene()
        moving,_ = self.check(self.texture)
        self.assertTrue(moving[0,0,32,32].isfinite())
        # Generate the camera signal by precisely tracking the static point.
        p = self.rays*10
        p[...,1] -= 1.5
        grid,_,_ = self.m.project_one(p,self.rig)
        image = self.t.nn.functional.grid_sample(self.texture,grid,align_corners=False)
        background,_ = self.check(image)
        self.assertTrue(background[0,0,32,32].isinf())

    def test_no_prior_flat_signal_and_unobservable_motion(self):
        self.setup_scene()
        self.assertFalse(self.check(self.texture,bank=False)[0][:,0].isfinite().any())
        self.texture = self.t.ones_like(self.texture)*100
        self.assertFalse(self.check(self.texture)[0][:,0].isfinite().any())
        self.setup_scene()
        self.old["ego"] = self.now["ego"]
        self.assertFalse(self.check(self.texture)[0][:,0].isfinite().any())

    def test_missing_track_wrong_old_surface_and_behind_occluder(self):
        self.setup_scene()
        self.old["actors"] = []
        self.assertFalse(self.check(self.texture)[0][:,0].isfinite().any())
        self.setup_scene()
        self.prior[:,1] = 2304
        self.assertFalse(self.check(self.texture)[0][:,0].isfinite().any())
        self.setup_scene()
        # Earlier foreground projection hits a third, nearer surface.
        self.prior[0,:,32,32] = self.t.tensor([1.,17.])
        self.assertTrue(self.check(self.texture)[0][0,0,32,32].isinf())

    def test_no_measured_background_or_car_rejection(self):
        self.setup_scene()
        original = self.src.clone()
        for k,d in ((2048,0),(1,10),(2048,2)):
            src = self.src.clone()
            src[:,0],src[:,1] = d,k
            self.assertFalse(self.check(self.texture,depth=src)[0][:,0].isfinite().any())
        self.t.testing.assert_close(self.src,original)

    def test_vote_neighbourhood_respects_both_identities(self):
        t = self.t
        owner = t.ones(1,7,7)
        key = owner*2048
        owner[:,:,4:] = 2
        key[:,:3,:] = 2049
        pos = t.where(owner>0)
        votes = t.where((owner==1)&(key==2048),1.,-1.)[pos]
        score = self.m.consensus(pos,owner,key,votes,t.ones_like(votes))
        t.testing.assert_close(score,votes)

    def test_null_branch_retains_ego_context_and_inputs(self):
        t = self.t
        k = t.zeros(1,16,16,dtype=t.long)
        k[:,:8,:8],k[:,:8,8:] = 1,72
        a,b = t.ones(1,9,2,2),t.ones(1,2,4,4)
        low,high = self.spread.abstain(a,b,k,4)
        self.assertTrue(a.all() and b.all() and low[:,:,0,0].all())
        self.assertFalse(low[:,:4,0,1].any() or low[:,-1,0,1].any())
        self.assertTrue(low[:,4:8,0,1].all())
        self.assertFalse(high[:,:,:2,2:].any())
        self.assertTrue(high[:,:,2:].all())

    def test_mixed_surface_keeps_unknown_depth_and_fraction(self):
        t = self.t
        z = t.ones(1,4,12)
        k = t.zeros_like(z,dtype=t.int)
        z[:,:,:4] = 0
        k[:,:2,4:8] = 522
        k[:,:,8:] = 2400
        fraction = self.pair.background_fraction(z,k)
        t.testing.assert_close(fraction,t.tensor([[[[0.,.5,1.]]]]))
        original = t.full_like(fraction,6)
        current = self.pair.route(original,2*original,fraction)
        t.testing.assert_close(current,t.tensor([[[[6.,9.,12.]]]]))

    def test_mass_control_preserves_null_and_unverified_views(self):
        t = self.t
        weights = t.tensor([[[.3,.3,.0],[.5,.5,.5]]])
        valid = t.tensor([[[True,True,True],[False,False,False]]])
        confirmed = t.tensor([[[True,False,True],[False,False,False]]])
        factor = self.mass.renormalize(weights,valid,confirmed)
        t.testing.assert_close(factor,t.tensor([[2.,1.,1.]]))

    def test_guard_matches_fine_rgb_receptive_field(self):
        from generator import FineRGB
        t = self.t
        with t.inference_mode():
            decoder = FineRGB(4)
            for p in decoder.parameters():
                p.fill_(.1)
            a = t.zeros(1,8,12,12)
            impulse = a.clone()
            impulse[:,:,5,5] = 1.
            support = (decoder(impulse)!=decoder(a)).any(1)
            self.assertEqual(int(support.sum()),22**2)
            self.assertTrue(support[:,11:33,11:33].all())
            for y,x in ((11,11),(32,32),(0,47),(47,0)):
                ids = t.zeros(1,48,48,dtype=t.long)
                ids[0,y,x] = 21
                gate = self.pair.protect(t.ones_like(a[:,:1]),ids)
                self.assertEqual(gate[0,0,5,5]==0,support[0,y,x])
                modified = self.pair.route(a,t.ones_like(a),gate)
                self.assertTrue(t.equal(decoder(a)[:,:,y,x],decoder(modified)[:,:,y,x]))

    def test_last_spatial_guard_with_irregular_silhouettes(self):
        from generator import FineRGB
        from diagnostics.corr32_boundary import protect_last
        t = self.t
        with t.inference_mode():
            decoder = FineRGB(4)
            a,b = t.randn(2,8,12,12),t.randn(2,8,12,12)
            bg = t.ones(2,48,48,dtype=t.bool)
            bg[0,0,:] = False
            bg[1,5:18,11:19] = False
            bg[1,-1,-1] = False
            output = protect_last(decoder,a,b,bg)
            keep = ~bg[:,None].expand_as(output)
            self.assertTrue(t.equal(output[keep],decoder(a).sigmoid()[keep]))
            self.assertTrue(t.equal(output[:,:,25:40],decoder(b).sigmoid()[:,:,25:40]))

    def test_choice_needs_clean_past_surface_or_measured_motion(self):
        from observation_choice import alternative
        from static_recall import Shot
        self.setup_scene()
        t = self.t
        _,record = self.check(self.texture,bank=False)
        def disputed(archive):
            chosen,_ = alternative(record,self.bound,self.src,self.now["ego"],self.rays,self.rig,archive)
            return chosen[0,0,32,32].isfinite()
        self.assertFalse(disputed([]))
        clear = t.ones_like(self.prior[:,:1])
        shot = Shot(np.eye(4),self.prior,None,None,clear,0)
        self.assertTrue(disputed([shot]))
        clear.zero_()
        self.assertFalse(disputed([shot]))
        clear.fill_(1)
        self.prior[:,1] += 1
        self.assertFalse(disputed([shot]))
        self.prior[:,1] -= 1
        self.prior[:,0] = 5
        self.assertFalse(disputed([shot]))
        self.prior[:,0] = 10
        _,record = self.check(self.texture)
        self.assertTrue(disputed([]))

    def test_positive_background_proof_control(self):
        from diagnostics.corr32_conservative import release
        t = self.t
        bound = t.ones(1,2,1,5)
        positions = t.where(bound[:,0]>0)
        one = t.ones(5)
        record = (positions,t.tensor([-.7,-.7,0.,-.5,-.6]),t.tensor([1,0,1,2,3]),
                  t.tensor([-.1,-.8,-.9,-.5,.8]),one.bool())
        result,_ = release(bound,record)
        self.assertEqual(result[0,0,0].isinf().tolist(),[False,False,False,True,False])

    def test_unavailable_motion_is_not_static_evidence(self):
        from observation_choice import VerifiedGenerator
        self.setup_scene()
        _,record = self.check(self.texture,bank=False)
        net = VerifiedGenerator.__new__(VerifiedGenerator)
        net.archive = []
        chosen,_ = net.decide(record,self.bound,self.src,self.now["ego"],self.rays,self.rig)
        self.assertTrue(chosen[0,0,32,32].isfinite())

    def test_rigid_pose_carries_the_same_local_point_across_yaw(self):
        self.setup_scene()
        current = self.now["actors"][0]
        rot = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        earlier = dict(current,rotation=rot.tolist(),bottom=[1.,4.,0.])
        self.old["actors"] = [earlier]
        mats = self.m.track_motion(self.now,self.old,self.rig).numpy()
        offset = np.array([.5,-.75,1.])
        p = np.r_[np.asarray(current["bottom"])+offset,1.]
        np.testing.assert_allclose((mats[1]@p)[:3],rot@offset+earlier["bottom"])
        np.testing.assert_allclose((mats[0]@p)[:3],p[:3]-self.old["ego"][:3,3])

    def test_missing_geometry_and_equal_motion_leave_first_surface_intact(self):
        from observation_choice import ChoiceGenerator
        self.setup_scene()
        self.old["ego"] = self.now["ego"]
        _,record = self.check(self.texture)
        net = ChoiceGenerator.__new__(ChoiceGenerator)
        net.archive = []
        selected,_ = net.decide(record,self.bound,self.src,self.now["ego"],self.rays,self.rig)
        self.assertFalse(selected[:,0].isfinite().any())
        blank = self.src.clone()
        blank[:,0] = 0
        _,record = self.check(self.texture,depth=blank)
        selected,_ = net.decide(record,self.bound,blank,self.now["ego"],self.rays,self.rig)
        self.assertFalse(selected[:,0].isfinite().any())

    def test_mapped_archive_cannot_serve_another_wall(self):
        from observation_choice import alternative
        from static_recall import Shot
        self.setup_scene()
        _,record = self.check(self.texture,bank=False)
        clear = self.t.ones_like(self.prior[:,:1])
        pose = np.eye(4)
        pose[0,3] = 2
        shot = Shot(pose,self.prior,None,None,clear,0)
        def blocked():
            bound,_ = alternative(record,self.bound,self.src,self.now["ego"],self.rays,self.rig,[shot])
            return bound[0,0,32,32].isfinite()
        self.assertFalse(blocked())
        self.prior[:,0] = 8
        self.assertTrue(blocked())
