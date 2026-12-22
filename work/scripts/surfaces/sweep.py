"""Batched NVRTC photometric range search. Current RGB, older RGB and visual poses only."""
from base45 import *
from paired_common import FC
from roadview import samples
import torch,ctypes as C
from collections import deque
import zipfile

here=Path(__file__).parent
out=Path(sys.argv[1])
root=ROOT/'runs/input'
isolate()
assert not (ROOT/'reports').exists() and not (ROOT/'private').exists()
rig=camera()
source=Source(root)
code={str(p.relative_to(ROOT)):digest(p) for p in (here/'sweep.py',here/'sweep.cu',here/'protocol.json',here/'job.sh',
        here/'base45.py',here.parent/'bounded_run.py',ROOT/'work/configs/resource_limits.json')}
assert code['work/scripts/surfaces/protocol.json']==meta(root/'plan.json')['protocol']
lags=meta(here/'protocol.json')['lags']
assert min(lags)>0 and max(lags)<=50
torch.manual_seed(0)
torch.cuda.init()
lib=Path(sys.prefix)/'lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13'
rtc=C.CDLL(str(lib))
cuda=C.CDLL('libcuda.so.1')
def verify_call(x):
    if x: raise RuntimeError(f'CUDA error: {x}')
def compile_cuda():
    pr=C.c_void_p()
    verify_call(rtc.nvrtcCreateProgram(C.byref(pr),(here/'sweep.cu').read_bytes(),b'sweep.cu',0,None,None))
    cap=torch.cuda.get_device_capability()
    flag=('--gpu-architecture=sm_%d%d'%cap).encode()
    err=rtc.nvrtcCompileProgram(pr,2,(C.c_char_p*2)(flag,b'--use_fast_math'))
    if err:
        size=C.c_size_t()
        rtc.nvrtcGetProgramLogSize(pr,C.byref(size))
        log=C.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(pr,log)
        raise ValueError(log.value)
    n=C.c_size_t()
    verify_call(rtc.nvrtcGetCUBINSize(pr,C.byref(n)))
    cubin=C.create_string_buffer(n.value)
    verify_call(rtc.nvrtcGetCUBIN(pr,cubin))
    verify_call(rtc.nvrtcDestroyProgram(C.byref(pr)))
    torch.empty(1,device='cuda')
    module=C.c_void_p()
    verify_call(cuda.cuModuleLoadData(C.byref(module),cubin))
    return module,hashlib.sha256(cubin.raw).hexdigest()
module,binary=compile_cuda()
def run(name,blocks,threads,*tensors):
    assert all(x.is_cuda and x.is_contiguous() for x in tensors)
    fn=C.c_void_p()
    verify_call(cuda.cuModuleGetFunction(C.byref(fn),module,name.encode()))
    ptrs=[C.c_void_p(x.data_ptr()) for x in tensors]
    args=(C.c_void_p*len(ptrs))(*(C.addressof(x) for x in ptrs))
    verify_call(cuda.cuLaunchKernel(fn,blocks,1,1,threads,1,1,0,C.c_void_p(torch.cuda.current_stream().cuda_stream),args,None))
def gpu(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda()
vec=samples(rig)[0]
gvec=gpu(vec)
mounts=rig['mounts'].astype('f')
rig4=gpu(mounts)
ground=rig['mid'][2,3]-6
poses=source.poses.astype('d')
history=deque(maxlen=max(lags))
active=(vec[...,2]>-.38)&(vec[...,2]<.25)&(np.linalg.norm(vec,axis=-1)>.9)
active[:,:5]=False;active[:,-5:]=False;active[:,:,:5]=False;active[:,:,-5:]=False
frames=[]
def correct(t,d,now):
    ages=[h for h in lags if h<=t]
    if len(ages)<3:return np.zeros_like(d)
    cams=(np.linalg.inv(poses[t])@poses[t-np.array(ages)])[:,None]@mounts
    height=mounts[:,None,None,2,3]+vec[...,2]*d-ground
    points=np.flatnonzero(active&(d>3.2)&(d<84)&(height>-.8)&(height<6.0)).astype('i')
    n=len(points)
    if n==0:return np.zeros_like(d)
    lookup=np.full(d.shape,-1,'i')
    lookup.flat[points]=np.arange(n,dtype='i')
    idx=gpu(points)
    opts=gpu(np.array([len(ages),FC,n,ground],'f'))
    field=torch.empty((n,192),device='cuda')
    prior=gpu(d)
    hyp=torch.zeros((d.size,4),device='cuda')
    result=torch.zeros_like(prior)
    pics=torch.stack([history[-k] for k in ages])
    run('match',n,192,idx,gvec,rig4,gpu(cams.astype('f')),now,pics,field,opts)
    run('fit',n,192,idx,gpu(lookup),prior,now,field,hyp)
    run('validate',(n+255)//256,256,idx,gvec,rig4,prior,now,hyp,result,opts)
    return result.cpu().numpy()
for t in range(N):
    d=source.get(t)
    im=np.zeros((*d.shape,4),'B')
    im[...,:3]=frame(t)
    now=gpu(im)
    change=correct(t,d,now)
    history.append(now)
    assert np.isfinite(change).all()
    key=np.flatnonzero(change).astype('i')
    ranges=np.abs(change.flat[key]).astype('f2')
    kind=np.where(change.flat[key]>0,1,2).astype('B')
    assert (ranges>.25).all() and (ranges<=120).all() and (d.flat[key]>.25).all()
    path=file_at(out,t)
    np.savez_compressed(path,key=key,range=ranges,kind=kind)
    row=dict(t=t,sha=digest(path),local=int((kind==1).sum()),far=int((kind==2).sum()))
    for level,name in enumerate(('patch','layers'),1):
        d.flat[key[kind==level]]=ranges[kind==level]
        row[name]=sha(d)
    frames.append(row)
    assert sum(x.stat().st_size for x in out.glob('*.npz'))<210_000_000
assert all(digest(ROOT/k)==v for k,v in code.items())
save(out/'freeze.json',dict(inputs=source.pins,code=code,space=version(),frames=frames,seed=0,lookahead=0,
     arch=torch.cuda.get_device_name(),torch=torch.__version__,compiler=digest(lib),binary=binary,peak=torch.cuda.max_memory_allocated()))
print('PASS sweep',[sum(r[k] for r in frames) for k in ('local','far')])
