import sys, hashlib, ctypes as C, torch
from pathlib import Path
import numpy as np
here=Path(__file__).parent
torch.manual_seed(0)
torch.cuda.init()
lib=Path(sys.prefix)/'lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13'
rtc=C.CDLL(str(lib))
cuda=C.CDLL('libcuda.so.1')
def verify_call(x):
    if x: raise RuntimeError(f'CUDA error: {x}')
def compile_cuda():
    pr=C.c_void_p()
    verify_call(rtc.nvrtcCreateProgram(C.byref(pr),(here/'curve.cu').read_bytes(),b'curve.cu',0,None,None))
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
