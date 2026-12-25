"""Measure native image scales only. Coordinates refer to pixel centres."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
out=Path('runs/scale01')
p=Path('runs/multi07_Town05/valcurve')
rig=json.loads((p.parent/'rig.json').read_text())
s=rig['sensors']
def images(t):
    return np.load(p/f'{t:03}_gt.npy'),np.load(p/f'{t:03}_fish.npy')
def project(db,x,y):
    x,y=np.broadcast_arrays(x,y)
    z=db['target'][y,x]*.01
    f=640/np.tan(np.deg2rad(55))
    pts=np.stack([z,z*(x+.5-640)/f,z*(359.5-y)/f,np.ones_like(z)],-1)@np.array(s['target'][0]).T
    for i,(name,*_) in enumerate(rig['rig']):
        keys=[name+k for k in ['forward','left','right','sky','ground']]
        faces=np.stack([pts@np.linalg.inv(s[k][0]).T for k in keys])
        j=faces[...,0].argmax(0)
        a,b,c=faces[0,...,:3].T
        r=np.maximum(np.hypot(b,c),1e-6)
        uv=319.5+np.stack([b,-c],1)*(640/np.pi*np.arctan2(r,a)/r)[:,None]
        d,u,v,_=faces[j,np.arange(len(j))].T
        scale=240/np.tan(np.deg2rad(46.5))/d
        col=(240+u*scale).astype(int).clip(0,479)
        row=(240-v*scale).astype(int).clip(0,479)
        seen=(a>0)&(np.linalg.norm(uv-319.5,axis=1)<318)&(abs(np.stack([db[k] for k in keys])[j,row,col]*.01-d)<.1+.01*d)
        yield i,uv,seen

def scan(a,uv):
    x,y=uv.T
    i,j=x.astype(int),y.astype(int)
    return sum(a[j+b,i+c].mean(1)*abs(1-c-x+i)*abs(1-b-y+j) for b in (0,1) for c in (0,1))
def period(a,x,y,h):
    # Independent columns avoid cancellation from sloped mortar lines.
    b=a[y:y+h,x:x+10].mean(2)
    r=np.arange(2,10,.01)
    amp=abs((np.exp(2j*np.pi*np.arange(h)/r[:,None])*np.hanning(h))@(b-b.mean(0)))
    return [float(r[amp.mean(1).argmax()]),r[amp.argmax(0)].tolist()]
def run():
    rows=[]
    for t,(l,r) in enumerate([(288,299),(281,293),(274,287),(268,280),(261,274),(254,267)],45):
        g,f=images(t)
        db=dict(np.load(f'runs/trace_depth01/valcurve/{t:03}.npz'))
        for i,uv,v in project(db,np.array([l,r]),212):
            if not v.all():continue
            sample=scan(f[i],np.linspace(*uv,3))
            rows.append(dict(t=t,cam=i,x=[l,r],uv=uv.tolist(),pitch=float(np.linalg.norm(uv[1]-uv[0])),
                             contrast=float(sample[1]-sample[[0,2]].mean())))
    print([(r['t'],r['cam'],round(r['contrast'],1))for r in rows])
    g,f=images(48)
    db=dict(np.load('runs/trace_depth01/valcurve/048.npz'))
    widths={i:np.linalg.norm(u[::2]-u[1::2],axis=1).tolist() for i,u,v in project(db,np.array([267,269,280,282]),212) if v.all()}
    lane=[]
    for y in [390,440,500,560]:
        x=round(714+(y-360)*.355)
        a=g[y,x-12:x+13].mean(1)
        l,r=np.where(a>(a.max()+np.median(a))*.5)[0][[0,-1]]+x-12
        for i,uv,v in project(db,np.array([l,r,x-3,x+3]),np.array([y,y,y-8,y+8])):
            if not v.all():continue
            tangent=uv[3]-uv[2]
            n=tangent[::-1]*[1,-1]/np.linalg.norm(tangent)
            d=np.arange(-16,16.01,.25)
            mid=uv[:2].mean(0)
            b=scan(f[i],mid+d[:,None]*n)
            lo=np.median(b[abs(d)>12])
            m=b>(lo+b[abs(d)<3].max())*.5
            if not m[64]:continue
            width=(np.argmin(m[64:])+np.argmin(m[64::-1])-1)*.25
            lane.append(dict(y=y,cam=i,target=int(r-l+1),mid=mid.tolist(),normal=n.tolist(),width=float(width)))
    print(lane)
    wall=np.load('runs/white07/straight/041_gt.npy')
    fish=np.load('runs/white07/straight/041_fish.npy')
    bricks=[period(wall,890,106,42),period(fish[0],493,148,27),period(fish[3],184,161,25)]
    (out/'scales.json').write_text(json.dumps(dict(window=rows,projected_two_px=widths,brick=bricks,lane=lane),indent=2))
    plate=Image.new('RGB',(1056,698),'#101e2c')
    pen=ImageDraw.Draw(plate)
    font=ImageFont.truetype('/usr/share/fonts/truetype/arphic/uming.ttc',20)
    def tile(i,j,a,x,y,w,h,z,label):
        left,top=352*j+8,232*i
        pen.text((left+5,top+5),label,font=font,fill='#ffffff')
        b=Image.fromarray(a[y:y+h,x:x+w]).resize((w*z,h*z),Image.Resampling.NEAREST)
        plate.paste(b,(left+(336-w*z)//2,top+33+(196-h*z)//2))
    tile(0,0,g,230,184,84,49,4,'窗格  |  第三人称  12 px')
    tile(0,1,f[0],101,261,42,24,8,'前鱼眼  3.2 px')
    tile(0,2,f[2],439,268,42,24,8,'左鱼眼  3.5 px')
    tile(1,0,wall,845,100,112,64,3,'砖纹  |  第三人称  6.9 px')
    tile(1,1,fish[0],454,130,84,49,4,'前鱼眼  4.1 px')
    tile(1,2,fish[3],146,150,84,49,4,'右鱼眼  2.7 px')
    for j,item in enumerate(lane[:3]):
        x,y=np.rint(item['mid']).astype(int)
        tile(2,j,f[item['cam']],x-42,y-24,84,49,4,'白线  |  '+rig['rig'][item['cam']][0]+'  %.1f px'%item['width'])
    plate.save(out/'review.png')
if __name__=='__main__':run()
