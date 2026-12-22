"""Frozen inputs and perspective geometry, posterior evaluation only."""
import csv,math,re,os
from numba import njit,prange
from frozen import *
from paired_common import UE_TO_FLU,FC
HERE=Path(__file__).parent
PROTO=meta(pin(HERE/'protocol.json'))
TRACE=ROOT/'reports/phase4/trace'
PROOF=meta(pin(TRACE/'receipt.json'))
pin(ROOT/'work/scripts/depth_trace/frozen.py',PROOF['programs']['frozen.py'])
pin(ROOT/'work/configs/resource_limits.json',PROOF['configuration'])
for file in ['shared.py','run.sh',Path(sys.argv[0]).name]:
    pin(HERE/file)
ORDER=list(PROTO['order'])
GROUP=np.full(256,ORDER.index('other'),'B')
for i,items in enumerate(PROTO['order'].values()):
    if items:
        GROUP[items]=i
assert N==PROTO['frames']==101 and PROTO['history']==50 and PROTO['pair_lag']==6
HW=832*480
MOUNT=RIG_DATA['mounts'].astype('d')
F=K[0,0].item()
assert F==K[1,1] and K[0,2]==415.5 and K[1,2]==239.5
G=grid_for(RIG_DATA).reshape(-1,3).astype('d')
EYE=VIEW[:3,3].astype('d')
ROT=VIEW[:3,:3].astype('d')
SENSOR_BASE,SENSOR_SLOPE=PROTO['sample_tolerance_m']
BLOCK_BASE,BLOCK_SLOPE=PROTO['occlusion_margin_m']
BOX=PROTO['identity_box_margin_m']
RGB_MAX=3*PROTO['point_rgb_mae']
FC=float(FC)
ALPHA=math.radians(PROTO['minimum_angle_deg'])
STRONG=PROTO['strong_rel']


def prev_table(name):
    rel=ROUTE+'/'+name+'.csv'
    with pin(TRACE/rel,PROOF['files'][rel]).open() as f:
        return list(csv.DictReader(f))


EXPECTED={(r['group'],int(r['t'])):r for r in prev_table('by_frame')}


def registration():
    lookup=np.broadcast_to(np.arange(65536,dtype='i4'),(32,65536)).copy()
    if not TURN:
        lookup.fill(-1)
        path=PRIOR/'review/visibility_8m'
        reg=meta(old(path/'registration.json'))
        more=meta(old(path/'matches.json'))
        for rec in reg['mapping']+more['extra']:
            label,who,sid=rec['tag'],rec['replay'],rec['source']
            assert lookup[label,who] in (-1,sid)
            lookup[label,who]=sid
    for who,actor_id in REF['actor_map'].items():
        assert actor_id in REF['source_actors']
        assert actor_id in [lookup[c,int(who)] for c in (14,15)]
    return lookup


def calibration():
    table=PRIOR/'study/env_cal'
    cal=meta(pin(table/'index.json'))
    np.testing.assert_allclose(cal['rig'],MOUNT,atol=1.e-6)
    physical=np.load(pin(table/'lut.npz',cal['table']))['vec'].reshape(-1,3)
    nominal=np.load(PREV/'audit/tables.npz')['vec'].reshape(-1,3)
    lengths=np.linalg.norm(physical,axis=1)
    valid=lengths>0
    assert (abs(lengths[valid]-1)<.005).all()
    assert np.max(abs(physical[valid]-nominal[valid]))<.006
    return nominal,physical,lengths


def transforms():
    tr=np.array([json.loads(s)['actors'] for s in old(TRUTH/'trace.jsonl').read_text().splitlines()[START:START+N]])
    ego=tr[:,0]
    path=np.load(old(PRIOR/'study/native5/pose.npy')).astype('d')
    np.testing.assert_allclose(UE_TO_FLU@np.linalg.inv(ego[0])@ego@UE_TO_FLU,path,atol=1.e-4)
    visual=np.load(old(PAIR/'study/native5/pose.npy')).astype('d')
    np.testing.assert_array_equal(visual,np.load(old(SWAP/'study/native5/pose.npy')))
    actors=meta(old((RAW if TURN else TRUTH)/'case.json'))['actors']
    relatives=np.empty_like(tr)
    relatives[:,0]=np.linalg.inv(path)
    by_id=np.full(65536,-1,'i4')
    bounds=np.zeros((N,len(actors),3,4))
    for j,item in enumerate(actors):
        if j==0:
            continue
        if REF['source_actors'][j] is not None:
            by_id[REF['source_actors'][j]]=j
        rel=UE_TO_FLU@np.linalg.inv(ego)@tr[:,j]
        relatives[:,j]=rel
        dims=np.array(list(map(float,re.findall(r'=(-?\d+\.\d+)',item['bbox']))))
        assert len(dims)==9 and np.all(dims[6:]==0)
        mat=np.linalg.inv(rel)[:,:3,:].copy()
        mat[:,:,3]-=dims[:3]
        bounds[:,j]=mat/(dims[None,3:6,None]+BOX)
    tx=np.zeros((N,51,len(actors),4,4))
    vtx=np.zeros((N,51,4,4))
    for t in range(N):
        steps=np.arange(min(t,50)+1)
        tx[t,steps]=relatives[t-steps]@np.linalg.inv(relatives[t])
        vtx[t,steps]=np.linalg.inv(visual[t])@visual[t-steps]
    tx[:,0]=np.eye(4)
    vtx[:,0]=np.eye(4)
    return tx,vtx,bounds,by_id


@njit(inline='always')
def transform(m,x,y,z):
    return (m[0,0]*x+m[0,1]*y+m[0,2]*z+m[0,3],
            m[1,0]*x+m[1,1]*y+m[1,2]*z+m[1,3],
            m[2,0]*x+m[2,1]*y+m[2,2]*z+m[2,3])


@njit(inline='always')
def actor(t,tag,oid,x,y,z,by_id,bounds):
    if tag==14 or tag==15:
        a=by_id[oid] if oid>=0 else -1
        if a<=0:
            return -1
        u,v,w=transform(bounds[t,a],x,y,z)
        if max(abs(u),abs(v),abs(w))>1.:
            return -2
        return a
    if (1<=tag<=11) or tag==20 or 23<=tag<=28:
        return 0
    return -1


@njit(inline='always')
def lens(m,x,y,z):
    dx,dy,dz=x-m[0,3],y-m[1,3],z-m[2,3]
    a=dx*m[0,0]+dy*m[1,0]+dz*m[2,0]
    b=dx*m[0,1]+dy*m[1,1]+dz*m[2,1]
    c=dx*m[0,2]+dy*m[1,2]+dz*m[2,2]
    h=math.sqrt(a*a+b*b)
    if c<-.105*h:
        return -1,0.,0.,0.
    rho=FC*math.atan2(h,c)
    if rho>=386:
        return -1,0.,0.,0.
    r=math.sqrt(dx*dx+dy*dy+dz*dz)
    if rho>=382 or r<=.25:
        return -2,r,0.,0.
    u=383.5+a*rho/max(1.e-10,h)
    v=383.5+b*rho/max(1.e-10,h)
    return round(v)*768+round(u),r,u,v


@njit(inline='always')
def occluded(gt,s,k,d):
    margin=max(BLOCK_BASE,BLOCK_SLOPE*d)
    if d<=.25+margin:
        return False
    for dy in (-768,0,768):
        for dx in (-1,0,1):
            r=gt[s,k+dy+dx]
            if r<=.25 or r>=d-margin:
                return False
    return True


@njit(inline='always')
def witness(gt,tag,ids,s,k,d,label,who):
    return (who>=0 and ids[s,k]==who and tag[s,k]==label and .25<gt[s,k]<=120
            and abs(gt[s,k]-d)<=SENSOR_BASE+SENSOR_SLOPE*d)


def arrays(include_p=True):
    shape=(N,4*PIX)
    g=np.empty(shape,'f')
    ids=np.empty(shape,'uint16')
    tags=np.empty(shape,'B')
    im=np.empty((*shape,3),'B')
    p=np.empty(shape if include_p else (1,1),'f')
    nominal,physical,lengths=calibration()
    for t in range(N):
        g[t]=dist(PRIOR,t).ravel()*lengths
        lab,who=audit(t,'tag','obj')
        ids[t],tags[t]=who.ravel(),lab.ravel()
        im[t]=rgb(t).reshape(-1,3)
        if include_p:
            p[t]=dist(PAIR,t).ravel()
    return (g,ids,tags,im,p,nominal,physical,lengths)


def target_arrays():
    lookup=registration()
    gt=np.empty((N,HW),'f')
    color=np.empty((N,HW,3),'B')
    lab=np.empty((N,HW),'B')
    sid=np.empty((N,HW),'i4')
    code=np.empty((N,HW),'B')
    group=np.full((N,HW),255,'B')
    for t in range(N):
        im,z,who,tag,ego=truth(t)
        m=((z>.25)&(z<=120)&~ego).ravel()
        gt[t],color[t],lab[t]=z.ravel(),im.reshape(-1,3),tag.ravel()
        sid[t]=lookup[lab[t],who.ravel()]
        a,b=states(t)
        code[t]=(4*a+b).ravel()
        group[t,m]=GROUP[lab[t,m]]
        assert (code[t,~m]==0).all()
        for i,k in enumerate(ORDER):
            assert (group[t]==i).sum()==int(EXPECTED[k,t]['n'])
    return gt,color,lab,sid,code,group


def masks(code):
    a,b=code//4,code%4
    return dict(all=np.ones(len(a),bool),gain=(a!=3)&(b==3),both=(a==3)&(b==3),loss=(a==3)&(b!=3),
        both_fail=(a!=3)&(b!=3),A_fail=(a!=3),B_fail=(b!=3),both_empty=(a==0)&(b==0),B_empty=b==0,
        A_wrong_gain=(a==1)&(b==3),A_empty_gain=(a==0)&(b==3))


def save_summary(rows,frames,**params):
    for file,items in [('summary.csv',rows),('frames.csv',frames)]:
        csv_out(file,items)
    finish(protocol=PROTO,outputs={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file()},**params)
