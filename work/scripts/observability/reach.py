"""All target exposures: visibility, colour and already-existing point candidates."""
from shared import *

# Bits are independent observations. A negative statement requires exhausting the whole window.
FLAGS='outside blocked uncertain identity box hit now repeated rgb p_bin p_rgb b_bin b_rgb relaxed same_label'.split()
OUTSIDE,BLOCKED,UNCERTAIN,IDENTITY,BOXBAD,HIT,NOW,MULTI,COLOR,PBIN,PCOLOR,BBIN,BCOLOR,NEIGHBOR,LABEL=[1<<i for i in range(len(FLAGS))]
DONE=MULTI|PCOLOR|BCOLOR
NECESSARY=OUTSIDE|BLOCKED|UNCERTAIN|IDENTITY|BOXBAD|HIT


@njit(inline='always')
def endpoint(ray,m,mt,r,pixel,z):
    if not .25<r<=120:
        return False
    x,y,h=transform(mt,ray[0]*r+m[0,3],ray[1]*r+m[1,3],ray[2]*r+m[2,3])
    x-=EYE[0]
    y-=EYE[1]
    h-=EYE[2]
    d=x*ROT[0,2]+y*ROT[1,2]+h*ROT[2,2]
    if abs(d-z)>max(.2,.02*z) or d<.25:
        return False
    u=F*(x*ROT[0,0]+y*ROT[1,0]+h*ROT[2,0])/d+415.5
    v=F*(x*ROT[0,1]+y*ROT[1,1]+h*ROT[2,1])/d+239.5
    return abs(u-pixel%832)<.5 and abs(v-pixel//832)<.5


@njit(parallel=True)
def inspect(t,pixels,depth,color,lab,sid,T,V,bounds,by_id,gt,ids,tag,im,p,nominal,length):
    out=np.zeros(len(pixels),np.uint16)
    for i in prange(len(pixels)):
        f=pixels[i]
        z0=depth[f]
        label,who=lab[f],sid[f]
        x=EYE[0]+z0*G[f,0]
        y=EYE[1]+z0*G[f,1]
        h=EYE[2]+z0*G[f,2]
        a=actor(t,label,who,x,y,h,by_id,bounds)
        if a<0:
            out[i]=BOXBAD if a==-2 else IDENTITY
            continue
        seen=0
        blocked=False
        unclear=False
        for dt in range(min(50,t)+1):
            s=t-dt
            xx,yy,hh=transform(T[dt,a],x,y,h)
            for j in range(4):
                m=MOUNT[j]
                key,d,u,v=lens(m,xx,yy,hh)
                if key==-1:
                    continue
                if key==-2:
                    unclear=True
                    continue
                k=j*PIX+key
                if witness(gt,tag,ids,s,k,d,label,who):
                    if seen&HIT:
                        seen|=MULTI
                    seen|=HIT|NEIGHBOR|LABEL
                    if dt==0:
                        seen|=NOW
                    diff=0.
                    for l in range(3):
                        diff+=abs(float(im[s,k,l])-float(color[f,l]))
                    good=diff<=RGB_MAX
                    if good:
                        seen|=COLOR
                    if not seen&PCOLOR and endpoint(nominal[k],m,V[dt],p[s,k],f,z0):
                        seen|=PBIN
                        if good:
                            seen|=PCOLOR
                    if not seen&BCOLOR and endpoint(nominal[k],m,V[dt],gt[s,k]/length[k],f,z0):
                        seen|=BBIN
                        if good:
                            seen|=BCOLOR
                elif not seen&HIT:
                    if not unclear and occluded(gt,s,k,d):
                        blocked=True
                        continue
                    unclear=True
                    if tag[s,k]==label and abs(gt[s,k]-d)<=SENSOR_BASE+SENSOR_SLOPE*d:
                        seen|=LABEL
                    if not seen&NEIGHBOR:
                        for v0 in (-768,0,768):
                            for u0 in (-1,0,1):
                                if witness(gt,tag,ids,s,k+v0+u0,d,label,who):
                                    seen|=NEIGHBOR
                                    break
                            if seen&NEIGHBOR:
                                break
            if seen&DONE==DONE:
                break
        if not seen&HIT:
            seen|=IDENTITY if who<0 else UNCERTAIN if unclear else BLOCKED if blocked else OUTSIDE
        out[i]=seen
    return out


def describe(x):
    result=dict(n=len(x))
    for i,k in enumerate(FLAGS):
        result[k]=int(np.count_nonzero(x&(1<<i)))
    assert sum(result[k] for k in FLAGS[:6])==len(x)
    assert result['p_rgb']<=result['p_bin']<=result['hit']<=result['relaxed']
    assert result['b_rgb']<=result['b_bin']<=result['hit']
    return result


def run():
    tx,vtx,boxes,index=transforms()
    depth,colors,labels,sid,code,group=target_arrays()
    gt,ids,tag,im,p,nom,phys,length=arrays()
    del phys
    frames=[]
    summary=[]
    for i,k in enumerate(ORDER):
        records=[]
        states0=[]
        for t in range(N):
            cells=np.flatnonzero(group[t]==i)
            if not len(cells):
                continue
            line=inspect(t,cells,depth[t],colors[t],labels[t],sid[t],tx[t],vtx[t],
                         boxes,index,gt,ids,tag,im,p,nom,length)
            assert np.all(line&NECESSARY)
            records.append(line)
            current=code[t,cells]
            states0.append(current)
            for bucket,sel in masks(current).items():
                if bucket in ('all','A_fail','B_fail','gain','both_empty'):
                    frames.append(dict(group=k,t=t,subset=bucket,**describe(line[sel])))
        if not records:
            continue
        data=np.concatenate(records)
        np.save(OUT/(k+'.npy'),data)
        for bucket,sel in masks(np.concatenate(states0)).items():
            summary.append(dict(group=k,subset=bucket,**describe(data[sel])))
        print('complete',k,len(data),flush=True)
    save_summary(summary,frames,flags=FLAGS,query='nearest nominal, corrected raw range, full 0..50')
if __name__=='__main__':
    run()
