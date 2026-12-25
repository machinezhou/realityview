"""Independent matrix check of the diagnostic's analytic witness projection."""
from trace_layers import *
def test():
    torch.set_num_threads(1)
    y,x=np.mgrid[2:720:4,2:1280:4]+.5
    f=640/math.tan(math.radians(55))
    v=(y-360)/f
    a=math.radians(21)
    rays=torch.tensor(np.stack([math.cos(a)-v*math.sin(a),(640-x)/f,-math.sin(a)-v*math.cos(a)]))
    for name in CASES:
        src=Path(read(Path('runs/s23/pairs',name,'manifest.json'))['source'])
        rig=read(src.parent/'rig.json')
        sensors=rig['sensors']
        agree=[]
        for t in [0,48,99]:
            with np.load(DEPTH/name/f'{t:03}.npz') as arc:
                z=arc['target'][2::4,2::4].astype(float)*.01
                points=np.stack([z,z*(x-640)/f,-z*v,np.ones_like(z)],-1)@np.array(sensors['target'][0]).T
                analytic=depth_visibility(arc,rig['rig'],rays,torch.tensor(z),{}).numpy()
                for j,(label,*_) in enumerate(rig['rig']):
                    keys=[label+k for k in ['forward','left','right','sky','ground']]
                    faces=np.stack([points@np.linalg.inv(sensors[k][0]).T for k in keys])
                    best=faces[...,0].argmax(0)
                    dep,u,w,_=np.take_along_axis(faces,best[None,:,:,None],0)[0].transpose(2,0,1)
                    fd=240/math.tan(math.radians(46.5))
                    ix=(240+fd*u/dep).astype(int)
                    iy=(240-fd*w/dep).astype(int)
                    truth=np.stack([arc[k] for k in keys])[best,iy.clip(0,479),ix.clip(0,479)]*.01
                    valid=(faces[0,:,:,0]>0)&(abs(truth-dep)<.1+.01*dep)
                    agree.append((valid==analytic[j]).mean())
        print(name,min(agree),np.mean(agree))
        assert min(agree)>.999
if __name__=='__main__':test()
