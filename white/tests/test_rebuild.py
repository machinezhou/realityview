"""Offline geometry invariants. Run under white11 for the renderer-specific cases."""
import importlib.util
import io
import unittest
from types import SimpleNamespace
import numpy as np

from rebuild.codec import encode_rgb, decode_rgb
from rebuild.reader import FrameReader, VALUES, model_tuple
from rebuild.surfaces import levels, tile_geometry


class SurfaceTests(unittest.TestCase):
    def test_lossless_stacks(self):
        for shape in [(4,8,8,3),(7,13,3),(2,5,11,3)]:
            original = np.arange(np.prod(shape)).astype('u1').reshape(shape)
            encoded,sha = encode_rgb(original)
            np.testing.assert_array_equal(decode_rgb(encoded,shape,sha),original)
            with self.assertRaises(ValueError):
                decode_rgb(encoded,shape,'wrong')

    @unittest.skipUnless(importlib.util.find_spec('torch'),'white_fit only')
    def test_paired_and_sequential(self):
        from rebuild.windows import frame_indices
        pair = {0:(0,1),1:(0,1)}
        self.assertEqual(frame_indices(1,50,pair),(False,[(0,t) for t in range(4,8)]))
        self.assertEqual(frame_indices(51,50,pair),(True,[(0,4),(0,5),(1,4),(1,5)]))
        self.assertEqual(frame_indices(76,50,pair),(True,[(0,6),(0,7),(1,6),(1,7)]))
        for epoch in (0,1,2):
            hits = [row for j in range(50) for row in frame_indices(epoch*50+j,50,pair)[1]]
            self.assertEqual(sorted(hits),[(c,t) for c in range(2) for t in range(100)])

    def test_independent_levels_and_missing_samples(self):
        points = np.array([(0,1,0.),(0,2,5.),(1,3,-4.),(2,2,0.)],
                          dtype=[('cell','u4'),('kind','u1'),('z','f4')])
        data = dict(points=points,shape=(2,2),labels=['Sidewalks','Bridge','Water'])
        (a,top),(b,low) = levels(data)
        self.assertEqual((a[0,0],top[0,0]),(5.,15))
        self.assertEqual((b[0,0],low[0,0]),(0.,12))
        self.assertTrue(np.isnan(a[0,1]))
        self.assertEqual(top[1,1],0)

    def test_curb_winding_and_no_void_fill(self):
        z = np.full((4,4),np.nan)
        c = np.zeros((4,4),'u1')
        z[1,1:3] = [0,.15]
        c[1,1:3] = [1,12]
        v = tile_geometry(z,c,np.zeros(2),.35,0)
        self.assertEqual(v.shape,(18,4))
        self.assertTrue(np.isfinite(v).all())
        self.assertTrue((v[:6,3]==0).all())
        triangles = v[:,:3].reshape(-1,3,3)
        normal = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        self.assertTrue((np.linalg.norm(normal,axis=1)>0).all())
        self.assertGreater(normal[-1]@normal[-2],0)
        self.assertTrue((normal[-2:,2]==0).all())

    def test_category_planes(self):
        ids = np.arange(len(VALUES),dtype='u1')
        new = model_tuple((0,1,2,ids))[3]
        np.testing.assert_array_equal(new[:12],ids[:12])
        self.assertEqual(len(np.unique(new)),len(ids))
        for k in (1,2):
            np.testing.assert_array_equal(new==k,ids==k)
        with self.assertRaises(ValueError):
            model_tuple((0,1,2,np.array([255],'u1')))

    def test_reader_boundaries(self):
        with FrameReader('legacy') as reader:
            with self.assertRaises(IndexError):
                reader.read('unused',-1)
            with self.assertRaises(ValueError):
                reader.window('unused',98)
            self.assertIsNone(reader.child)


@unittest.skipUnless(importlib.util.find_spec('moderngl'),'white11 only')
class RebuildTests(unittest.TestCase):
    def test_causal_seek(self):
        from rebuild.replay import Replay
        visits = []
        class Dummy:
            def draw(self,frame,key):
                visits.append((frame,key,bool(self.last)))
                self.last = {'track':1}
                return key
        r = Replay(lambda c:Dummy())
        def scene(name):
            return SimpleNamespace(root=name,scene_key='same',frames=range(100),
                                   snapshot=lambda i:(i,name))
        for name,t in [('a',0),('a',1),('a',9),('b',10),('a',0)]:
            r.read(scene(name),t)
        self.assertEqual(visits,[(0,'a',False),(1,'a',True),(8,'a',False),(9,'a',True),
                                 (9,'b',False),(10,'b',True),(0,'a',False)])

    def test_zip_and_key_order(self):
        from rebuild.replay import archive,KEYS
        for mode in (False,True):
            arrays = [np.full((3,4),i,'f4') for i in range(6)]
            raw = archive(arrays,mode)
            self.assertEqual(raw,archive(arrays,mode))
            with np.load(io.BytesIO(raw),allow_pickle=False) as f:
                self.assertEqual(tuple(f.files),KEYS)
                for i,k in enumerate(KEYS):
                    np.testing.assert_array_equal(f[k],arrays[i])

    def test_exclude_non_training(self):
        from diagnostics.cache26 import training_path
        for split,town in [('validation','Town05'),('development','Town04'),('train','Town10HD')]:
            with self.assertRaises(ValueError):
                training_path(SimpleNamespace(spec=dict(split=split,map=town,name='protected')),0)

    def test_actor_bounds(self):
        from rebuild.actors import actor_mesh
        for kind in ['bus','truck','pickup','van','pedestrian','bicycle','rider','motorcycle','motorcycle_rider']:
            v,t = actor_mesh(kind,(1.9,.7,1.7))
            self.assertEqual(len(v)%3,0)
            np.testing.assert_allclose(np.ptp(v[:,:3],axis=0),[1.9,.7,1.7],atol=1e-5)
            self.assertEqual(v[:,2].min(),0.)
            self.assertTrue((v[:,3]==0).all())
        with self.assertRaises(ValueError):
            actor_mesh('unrecognized',(4.,1.,1.))

    def test_no_filled_steel_rail(self):
        from rebuild.objects import roadside
        rail = dict(center=[0,0,.38],half=[1.6,.154,.38],rotation=np.eye(3),form='rail')
        v = roadside(rail,{})
        self.assertTrue(np.isfinite(v).all())
        self.assertTrue(np.any(v[:,2]<.05))
        self.assertFalse(np.any((v[:,2]<.23)&(np.abs(v[:,0]-.65)<.2)))

    def test_conifer_has_tapered_top_and_open_base(self):
        from rebuild.objects import conifer
        p = conifer(np.array([3.,4.,6.]))
        radius = np.linalg.norm(p[:,:2]/[3.,4.],axis=1)
        self.assertTrue(np.isfinite(p).all())
        self.assertGreater(p[:,2].min(),-4.)
        self.assertLess(radius[p[:,2]>3.].max(),.4)
        self.assertGreater(radius.max(),.7)
        self.assertLess(radius.max(),1.)

    def test_palm_has_open_space_under_fronds(self):
        from rebuild.objects import palm
        half = np.array([2.,3.,2.5])
        p = palm(half) / half
        self.assertEqual(len(p)%3,0)
        self.assertGreater(p[:,2].min(),.25)
        self.assertLessEqual(np.abs(p).max(),1.)
        self.assertTrue(np.isfinite(p).all())

    def test_actor_intersection_counts(self):
        from diagnostics.visibility26 import compare
        ids = np.array([0,1,1,2,2,1024,0],dtype='u4')
        mask = np.array([1,1,1,0,2,2,3],dtype='u1')
        np.testing.assert_array_equal(compare(ids,mask,2),[[3,2,2],[2,2,1]])

    def test_causal_external_sr(self):
        from rebuild.live import static_triangles, LiveRenderer
        floor = [[-5,-10,0],[25,-10,0],[25,10,0],[-5,-10,0],[25,10,0],[-5,10,0]]
        with self.assertRaises(ValueError):
            static_triangles([(5,12,1024,floor)],4)
        with self.assertRaises(ValueError):
            static_triangles([(3,12,1,floor)],4)
        def actor(k,name,size,xyz):
            return dict(track=k,category=name,size=size,rotation=np.eye(3),bottom=xyz)
        ego = actor(1,'sedan',[4.6,1.8,1.5],[0,0,0])
        pedestrian = actor(2,'pedestrian',[.6,.6,1.75],[6,2,0])
        rider = actor(3,'bicycle',[.6,.6,1.75],[6,-2,0])
        sr = dict(ego=np.eye(4),ns=1,actors=[ego,pedestrian,rider])
        renderer = LiveRenderer(ego['size'])
        try:
            ground = [(1,12,1024,floor)]
            z,_,c,k,_,a = renderer.draw_snapshot(sr,ground)
            self.assertFalse((a[...,3]&2).any())
            for idx,code in [(1,2),(2,17),(3,18),(1024,12)]:
                self.assertTrue((k==idx).any())
                self.assertTrue((c[k==idx]==code).all())
            self.assertFalse(a[k!=1,0].any())
            with self.assertRaises(ValueError):
                renderer.draw_snapshot(sr,ground)
            sr['ns'] = 2
            sr['actors'] = [ego,rider,pedestrian]
            _,_,c,k,m,a = renderer.draw_snapshot(sr,[])
            self.assertFalse((k==1024).any())
            self.assertTrue((c[k==3]==17).all())
            self.assertTrue((a[k==3,3]&2).any())
            self.assertLess(float(np.abs(m).max()),.01)
            self.assertFalse((renderer.draw_snapshot(sr,[],reset=True)[5][...,3]&2).any())
        finally:
            renderer.close()

    def test_visibility_includes_intersecting_box(self):
        from rebuild.scene import frustum
        p = np.array([[0,0,-10],[0,0,20],[100,0,10],[150,0,70]])
        r = np.array([[1,1,1],[1,1,1],[1,1,1],[60,1,1]])
        np.testing.assert_array_equal(frustum(np.eye(4),p,r),[1,3])


if __name__=='__main__':
    unittest.main()
