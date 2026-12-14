"""Exercise CUDA computation and require the upstream extension to compile."""
import json
import sys
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'upstream/open-reality-view'))
assert torch.cuda.is_available()
x=torch.arange(256,dtype=torch.float32,device='cuda').reshape(16,16)
y=x@x.T
torch.cuda.synchronize()
torch.testing.assert_close(y.cpu(),x.cpu()@x.cpu().T)
print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),'capability':torch.cuda.get_device_capability(),'architectures':torch.cuda.get_arch_list(),'matmul':'PASS'}),flush=True)
from rv import cuda_kernels
assert cuda_kernels.lib() is not None, 'Upstream CUDA extension failed to compile'
print('CUDA extension compile PASS',flush=True)
