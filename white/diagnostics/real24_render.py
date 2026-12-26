"""Rasterize a causal simulated SR with the production shaders and the fixed camera."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from geometry import Renderer,OPT,ASSET
from pair import save_geometry
from scenery import BASE,BOX,PALETTE
from diagnostics.real24_camera import local,read,save,sha


def follow():
    pitch=np.deg2rad(21)
    c,s=np.cos(pitch),np.sin(pitch)
    return np.array([[c,0,s,-8.],[0,1,0,0],[-s,0,c,6.],[0,0,0,1]])


def actor(track,size,pose):
    return dict(track=track,category='sedan',size=size,bottom=pose[:3,3].tolist(),
                rotation=pose[:3,:3].tolist(),velocity=None,confidence=None)


def surfaces(ego,lines,statics):
    # Short-range level ground hypothesis. No geometry assigned to the far field.
    floor=np.array([[-6,-7],[-6,7],[9,-7],[9,7]])[[0,1,2,2,1,3]]
    pieces=[np.column_stack([floor,np.zeros((6,2))])]
    for segment in lines:
        a,b=np.asarray(segment)
        d=b-a
        n=np.array([-d[1],d[0]])*.05/np.linalg.norm(d)
        points=np.array([a+n,a-n,b+n,b-n])[[0,1,2,2,1,3]]
        pieces.append(np.column_stack([points,np.full(6,.006),np.full(6,2.)]))
    fixed=np.vstack(pieces)
    fixed[:,:3]=fixed[:,:3]@ego[:3,:3].T+ego[:3,3]
    boxes=[fixed]
    for key,xyz,size,R in statics:
        tag=-(11*65536+BASE+key)
        vertices=(BOX*(np.asarray(size)/2))@R.T+xyz+[0,0,size[2]/2]
        boxes.append(np.column_stack([vertices,np.full(len(vertices),tag)]))
    return np.vstack(boxes).astype('f4')


def add_anchor(item,camera,ego):
    # A manually identified ground contact from the current raw frame. Height, heading,
    # footprint and the contact-to-centre offset are explicit hypotheses.
    ray=camera.unproject(np.array(item['pixel'],dtype=float))
    if ray[2]>=-.08 or not camera.project(ray)[1]:
        raise ValueError('Unreliable contact ray')
    contact=camera.center-ray*camera.center[2]/ray[2]
    x,y=contact[:2]+np.array(item['offset_xy'])
    a=np.radians(item['yaw_deg'])
    c,s=np.cos(a),np.sin(a)
    return ego@np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1.]])


def wall_vertices(ego,walls,t):
    """Untracked wall proposals must not inherit another observation's history."""
    if len(walls)>128 or BASE+128*t+len(walls)>=65536:
        raise ValueError('Wall instance range')
    for j,wall in enumerate(walls):
        x,y=wall['axis']
        R=np.array([[x,-y,0],[y,x,0],[0,0,1.]])
        size=np.asarray(wall['size'])
        vertices=(BOX*(size/2))@R.T+[*wall['xy'],size[2]/2]
        vertices=vertices@ego[:3,:3].T+ego[:3,3]
        tag=-(8*65536+BASE+128*t+j)
        yield np.column_stack([vertices,np.full(len(vertices),tag)])


def render(source,out,annotation,calibration):
    from diagnostics.real24_camera import avm_cameras
    data=read(source/'observations.json')
    if data.get('format')=='ocam':
        if annotation:
            raise ValueError('OCam uses scan proposals only')
    else:
        cameras,_=avm_cameras(read(calibration))
    assert sha(calibration)==data['calibration']
    assert sha(source/'domain.npy')==data['domain']
    domain=np.load(source/'domain.npy',allow_pickle=False)
    np.save(out/'domain.npy',domain)
    records=data['records']
    anchors=read(annotation) if annotation else []
    if any(a['frame']<0 or a['frame']>=len(records) or a['kind'] not in ('post','parked_vehicle') for a in anchors):
        raise ValueError('Invalid static SR')
    size=data['size']
    renderer=Renderer(dict(size=size),[([[0,0,0],[0,1,0]],[[1,0,0],[1,1,0]],('NONE',0),('NONE',0))])
    for item in anchors:
        if item['kind']=='parked_vehicle':
            # Unknown body type: simple box with no fictitious sedan lamp anchors.
            dims=tuple(item['size'])
            if dims==tuple(size):
                raise ValueError('Conflicting mesh keys')
            points=(BOX+[0,0,1])*np.asarray(dims)/2
            verts=np.column_stack([points,np.zeros(len(points))]).astype('f4')
            buf=renderer.ctx.buffer(verts.tobytes())
            renderer.vehicles[dims]=renderer.ctx.simple_vertex_array(renderer.program,buf,'vertex')
    buffer=renderer.ctx.buffer(reserve=2**20,dynamic=True)
    renderer.mesh[0]=renderer.ctx.simple_vertex_array(renderer.program,buffer,'vertex')
    sequence=[]
    counts=[]
    for t,r in enumerate(records):
        name=f'{t:03}'
        raw=source/(name+'_fish.npy')
        assert sha(raw)==r['fish']
        (out/raw.name).hardlink_to(raw)
        ego=np.asarray(r['pose'])
        if r['reset']:
            renderer.last.clear()
            objects={}
        for j,item in enumerate(anchors):
            if t==item['frame']:
                view=item['camera']
                assert r['hashes'][view]==item['source_sha']
                objects[j]=(item,add_anchor(item,cameras[view],ego))
        actors=[actor(1,size,np.eye(4))]
        statics=[]
        for j,(item,world) in objects.items():
            if item['kind']=='post':
                statics.append((j,world[:3,3],item['size'],world[:3,:3]))
            else:
                actors.append(dict(actor(j+2,item['size'],np.linalg.inv(ego)@world),category='parked_vehicle'))
        sr=dict(frame=t,ns=r['ns'],ego=ego.tolist(),actors=actors,ego_lights=[None]*3,
                ego_valid=[False]*3,lines=r['lines'],static_ids=list(objects))
        view=OPT@np.linalg.inv(ego@follow())
        v=surfaces(ego,r['lines'],statics)
        if r.get('walls'):
            assert data['format']=='ocam' and r['previous_scan'] and not r['reset']
            sr['walls']=r['walls']
            v=np.vstack([v,*wall_vertices(ego,r['walls'],t)]).astype('f4')
        assert len(v)*16<=buffer.size
        # Degenerate vertices do not cover any pixels. Keep the same FBO for motion.
        buffer.write(v.tobytes()+bytes(buffer.size-v.nbytes))
        z,n,c,k,m,a=renderer.draw(sr,view)
        valid=z>0
        history=(a[:,:,3]&2)>0
        assert (k==1).any() and np.array_equal(valid,c>0)
        assert np.array_equal(valid,(a[:,:,3]&1)>0)
        assert all(np.isfinite(x).all() for x in (z,n,m))
        assert not m[~history].any() and not (r['reset'] and history.any())
        assert np.allclose(np.linalg.norm(n[:,:,:3][valid].astype('f4'),axis=1),1,atol=.002)
        save_geometry(out/(name+'.npz'),True,z=z,normal=n,semantic=c,instance=k,backward=m,attributes=a)
        save(out/(name+'.json'),sr)
        counts.append(dict(valid=int(valid.sum()),history=int(history.sum()),mark=int((a[:,:,1]>0).sum()),
                           actors=[int((k==j+1).sum()) for j in range(len(actors))]))
        if t%10==0 or t==len(records)-1:
            preview=PALETTE[c].copy()
            preview[a[:,:,1]>0]=255
            Image.fromarray(preview).save(out/(name+'_sr.png'))
        sequence.extend([raw.name,name+'.npz',name+'.json'])
    files={p:sha(out/p) for p in ['domain.npy']+sequence}
    save(out/'sealed.json',dict(causal=True,lights='unknown',observations=sha(source/'observations.json'),
         calibration=data['calibration'],anchors=sha(annotation) if annotation else None,
         sources={str(p):sha(p) for p in [Path(__file__),Path('white/pair.py'),Path('white/scenery.py'),
                 Path('white/geometry.py'),Path(__file__).with_name('real24_camera.py'),ASSET]},
         rig=data['rig'],times=[r['ns'] for r in records],reset=[r['reset'] for r in records],
         counts=counts,files=files,renderer=renderer.ctx.info['GL_RENDERER'],follow=follow().tolist()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('out')
    p.add_argument('calibration')
    p.add_argument('--annotation')
    a=p.parse_args()
    render(local(a.input),local(a.out),local(a.annotation) if a.annotation else None,local(a.calibration))
