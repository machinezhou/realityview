"""Produce geometry first, then review RGB in a separate pass. Run from repo root."""
import hashlib, subprocess, sys, os, zipfile
from scenery import compile_map,BASE,PALETTE
from PIL import Image, ImageDraw
from geometry import (np, json, Path, ASSET, W, H, F, FLIP, OPT, Renderer, snapshot)

class RouteRejected(Exception):
    """Unusable initial association or ego occlusion in a captured route."""


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_text())

def save(p,data):
    with p.open('x') as f: json.dump(data,f,indent=2)

def project(points,rig):
    # Ego FLU coordinates. Pixel positions relative to top-left image corner.
    result=[]
    for _,x,y,z,yaw in rig['rig']:
        u,v,h=(points-[x,-y,z]).T
        a=np.deg2rad(yaw)
        forward=u*np.cos(a)-v*np.sin(a)
        right=-u*np.sin(a)-v*np.cos(a)
        rho=np.hypot(right,h)
        scale=640/np.pi*np.arctan2(rho,forward)/np.maximum(rho,1e-10)
        result.append(np.column_stack((320+right*scale,320-h*scale,forward)))
    return result

def save_geometry(path,compressed,**arrays):
    if not compressed:
        np.savez(path,**arrays)
        return
    # Standard NPZ, level 1 DEFLATE. Retain native dtype, shape and every bit.
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for key,array in arrays.items():
            with archive.open(key+'.npy','w') as stream:
                np.lib.format.write_array(stream,array,allow_pickle=False)
    with np.load(path,allow_pickle=False) as restored:
        assert set(restored.files)==set(arrays)
        for key,original in arrays.items():
            value=restored[key]
            assert (original.shape==value.shape and original.dtype==value.dtype and
                    original.tobytes()==value.tobytes()),(path,key)

def build(src,dst,rig,inventory,omit_traffic=False,compressed=False):
    roads=src.parent/'roads.json'
    marks=src.parent/'markings.json'
    layer=compile_map(load(inventory))
    assert rig['map']==layer['map']
    marking_data=load(marks)
    g=Renderer(rig,load(roads),None if marking_data.get("method")=="OpenDRIVE" else marking_data,layer)
    table=np.array([o['semantic'] for o in layer['elements']])
    target,attrs=rig['sensors']['target']
    assert [float(attrs[k]) for k in ('image_size_x','image_size_y','fov')]==[W,H,110]
    pitch=np.radians(21)
    co,si=np.cos(pitch),np.sin(pitch)
    np.testing.assert_allclose(np.array(target)[:3,:3],[[co,0,si],[0,1,0],[-si,0,co]],atol=1e-6)
    out=dst/'input'
    out.mkdir()
    save(out/'static.json',layer)
    static_hash=sha(out/'static.json')
    prev=None
    frames=[]
    for t in range(100):
        name=f'{t:03}'
        path=src/(name+'.json')
        frame=load(path)
        if t:
            assert frame['frame']==frames[-1]['frame']+1
            assert abs(frame['ns']-prev[0]-100000000)<1000
        sr,prev,view=snapshot(frame,rig,prev)
        if omit_traffic:sr['actors']=sr['actors'][:1]
        signal=load(src/(name+'_ego2.json'))
        assert signal['frame']==sr['frame']
        sr['static_layer']='static.json'
        sr['ego_lights']=signal['state']
        sr['ego_valid']=signal['valid']
        z,n,c,k,m,a=g.draw(sr,view)
        valid=z>0
        assert np.array_equal(valid,c>0) and np.array_equal(valid,a[:,:,3]&1)
        assert np.array_equal(c==2,(k>0)&(k<BASE))
        assert np.all(k[c==2]<=len(sr['actors']))
        fixed=k>=BASE
        assert np.array_equal(c>=3,fixed)
        assert np.array_equal(c[fixed],table[k[fixed]-BASE])
        assert not a[fixed,:3].any()
        assert all(np.isfinite(v).all() for v in [z,n,m])
        assert np.allclose(np.linalg.norm(n[:,:,:3][valid].astype('f4'),axis=1),1,atol=.002)
        assert not np.any(m[(a[:,:,3]&2)==0])
        if not t: assert not (a[:,:,3]&2).any()
        if not ((k==1).any() and (a[:,:,0]==5).any() and (a[:,:,0]==6).any()):
            raise RouteRejected((t,"occluded ego or lamp anchors"))
        anchors=[]
        for actor in sr['actors']:
            p=view@sr['ego']@np.r_[actor['bottom'],1]
            anchors.append((p[:2]*F/p[2]+[W/2,H/2]).tolist())
        path_g=out/(name+'.npz')
        save_geometry(path_g,compressed,z=z,normal=n,semantic=c,instance=k,backward=m,attributes=a)
        save(out/(name+'.json'),sr)
        frames.append(dict(frame=sr['frame'],ns=sr['ns'],source=sha(path),geometry=sha(path_g),
                           anchors=anchors,history=int(np.count_nonzero(a[:,:,3]&2)),
                           static_pixels=np.bincount(c.ravel(),minlength=len(PALETTE))[3:].tolist(),
                           vehicle_pixels=np.bincount(k[c==2],minlength=1+len(sr['actors']))[1:].tolist()))
    save(dst/'manifest.json',dict(source=str(src),omit_traffic=omit_traffic,rig=sha(src.parent/'rig.json'),roads=sha(roads),
        static=static_hash,inventory=sha(inventory),markings=sha(marks),asset=sha(ASSET),renderer=g.ctx.info['GL_RENDERER'],gl=g.ctx.info['GL_VERSION'],
        sources={p.name:sha(p) for p in Path('white').glob('*.py')},frames=frames))

def edges(x):
    a=np.zeros(x.shape,bool)
    a[1:]|=x[1:]!=x[:-1]
    a[:,1:]|=x[:,1:]!=x[:,:-1]
    return a

def review(src,dst,rig):
    # Evaluation only. GT and labels never enter the geometry pass.
    manifest=load(dst/'manifest.json')
    for label,shape in [('pair',(1920,1080)),('target',(W,H))]:
        proc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-s','%dx%d'%shape,'-r','10','-i','-','-c:v','libx264','-threads','4','-preset','veryfast',
            '-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(dst/(label+'.mp4'))],stdin=subprocess.PIPE)
        if label=='pair': pair=proc
        else: raw=proc
    log=[]
    try:
        for t,entry in enumerate(manifest['frames']):
            stem=f'{t:03}'
            gtfile=src/(stem+'_gt.npy')
            fishfile=src/(stem+'_fish.npy')
            gt=np.load(gtfile)
            fish=np.load(fishfile)
            assert gt.shape==(H,W,3) and fish.shape==(4,640,640,3)
            assert gt.dtype==fish.dtype==np.uint8
            raw.stdin.write(gt.tobytes())
            with np.load(dst/'input'/(stem+'.npz')) as g:
                z,c,k,a=[g[s] for s in ('z','semantic','instance','attributes')]
            debug=PALETTE[c]
            line=a[:,:,1]>0
            debug[line]=[88,190,224]
            debug[a[:,:,0]>0]=[245,88,64]
            overlay=gt.copy()
            overlay[edges(c)]=[0,255,190]
            overlay[edges(line)]=[10,180,255]
            im=Image.fromarray(overlay)
            pen=ImageDraw.Draw(im)
            for x,y in entry['anchors']:
                pen.line((x-7,y,x+7,y),fill='magenta',width=2)
                pen.line((x,y-7,x,y+7),fill='magenta',width=2)
            # Sample road boundaries in the target and backproject them onto the fisheyes.
            rows,cols=np.where((c==1)&(edges(c)|line))
            depth=z[rows,cols]
            pts=np.column_stack(((cols+.5-W/2)/F,(rows+.5-H/2)/F,np.ones(len(rows))))*depth[:,None]
            base=np.eye(4)
            base[:3,3]=rig['base']
            cam=FLIP@np.linalg.inv(base)@rig['sensors']['target'][0]@FLIP@OPT.T
            world=pts@cam[:3,:3].T+cam[:3,3]
            canvas=Image.new('RGB',(1920,1080),(12,18,28))
            canvas.paste(Image.fromarray(gt),(0,0))
            canvas.paste(Image.fromarray(debug).resize((640,360)),(1280,0))
            canvas.paste(im.resize((640,360)),(1280,360))
            draw=ImageDraw.Draw(canvas)
            for i,(rgb,uv) in enumerate(zip(fish,project(world,rig))):
                valid=(uv[:,2]>0)&(world[:,0]<35)
                x,y=uv[valid,:2].astype(int).T
                cue=rgb.copy()
                cue[y,x]=[20,220,255]
                canvas.paste(Image.fromarray(cue).resize((360,360)),(360*i,720))
                draw.text((360*i+10,730),rig['rig'][i][0].upper(),fill='white')
            draw.multiline_text((1460,760),f"{src.name}    {t:03} / 099    CARLA {entry['frame']}\n\nTOP     Original RGB | Geometry / Overlay\nGREEN   Surface boundaries\nPINK    Bottom centers\nCYAN    Asset lane markings / road guides\nRED     Lamp zones, not emission\n\n10 Hz   |   V1.1   |   Geometry review",fill='white',spacing=9)
            pair.stdin.write(canvas.tobytes())
            if t in (0,49,99): canvas.save(dst/(stem+'.png'))
            log.append(dict(t=t,gt=sha(gtfile),fish=sha(fishfile),labels=sha(src/(stem+'_labels.json'))))
    finally:
        for p in (pair,raw): p.stdin.close()
        assert pair.wait()==raw.wait()==0
    save(dst/'review.json',log)

if __name__=='__main__':
    src,dst,inventory=map(Path,sys.argv[1:])
    assert dst.resolve().parent==Path('runs').resolve()
    assert int(subprocess.check_output(['du','-sB1','.']).split()[0])+8*10**9<load(Path('work/configs/resource_limits.json'))['project_disk_bytes']
    dst.mkdir()
    rig=load(src.parent/'rig.json')
    build(src,dst,rig,inventory)
    review(src,dst,rig)
