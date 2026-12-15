"""Extract byte-identical state_dict storages from the official ZIP checkpoint.

Whitelist-unpickle metadata only, range-fetch model storage (not optimizer),
validate ZIP CRC for every storage, then save an inference-only state dict.
"""
import argparse, collections, concurrent.futures, hashlib, io, json, os, pickle
from pathlib import Path
import struct, subprocess, threading, time, zlib, zipfile
import requests

ROOT = Path(__file__).resolve().parents[2]

p = argparse.ArgumentParser();p.add_argument('--workers', type=int, default=16);p.add_argument('--seconds',type=int,default=3600);p.add_argument('--metadata-only',action='store_true');p.add_argument('--variant',choices=['gradual','direct'],default='gradual');p.add_argument('--memory-transfer',action='store_true');p.add_argument('--reuse-gradual',action='store_true');args=p.parse_args()
URL=f'https://gcd.cs.columbia.edu/checkpoints/pardom_{args.variant}_rgb.ckpt'
out=ROOT/'data/models/gcd';out.mkdir(parents=True,exist_ok=True)
report=ROOT/('reports/gcd' if args.variant=='gradual' else 'reports/gcd_direct');report.mkdir(exist_ok=True)
final=out/f'pardom_{args.variant}_rgb_state.pt'
if final.exists():raise SystemExit('Verified/final weight path already exists; refusing overwrite')
t0=time.monotonic();deadline=t0+args.seconds
head=requests.head(URL,timeout=30);head.raise_for_status();total=int(head.headers['Content-Length']);etag=head.headers['ETag']
def fetch(start,end):
 if time.monotonic()>deadline:raise TimeoutError('download time budget reached')
 r=requests.get(URL,headers={'Range':f'bytes={start}-{end}','If-Match':etag},timeout=(15,60))
 r.raise_for_status()
 if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}' or len(r.content)!=end-start+1:
  raise RuntimeError('invalid byte range response')
 return r.content
class Remote(io.RawIOBase):
 def __init__(self):self.pos=0
 def seek(self,n,w=0):self.pos=n if w==0 else self.pos+n if w==1 else total+n;return self.pos
 def tell(self):return self.pos
 def read(self,n=-1):
  n=min(total-self.pos,n if n>=0 else total-self.pos)
  if n<=0:return b''
  b=fetch(self.pos,self.pos+n-1);self.pos+=len(b);return b
 def seekable(self):return True
# ZIP metadata contains offsets and CRCs; no model construction or pickle globals execute.
z=zipfile.ZipFile(Remote());infos=z.infolist();meta=z.read('archive/data.pkl')
def tensor(storage,offset,size,stride,*unused):return dict(storage=storage,offset=offset,size=size,stride=stride)
class Metadata(pickle.Unpickler):
 def find_class(self,m,n):
  allowed={('collections','OrderedDict'):collections.OrderedDict,('torch','FloatStorage'):'float32',('torch._utils','_rebuild_tensor_v2'):tensor}
  if (m,n) not in allowed:raise ValueError(f'unsupported metadata global {m}.{n}')
  return allowed[m,n]
 def persistent_load(self,pid):
  if pid[0]!='storage' or pid[1]!='float32':raise ValueError(pid)
  return dict(key=pid[2],numel=pid[4],dtype=pid[1])
state=Metadata(io.BytesIO(meta)).load()['state_dict']
(ROOT/f'work/tmp/gcd-{args.variant}-state-manifest.json').write_text(json.dumps(state))
keys={v['storage']['key'] for v in state.values()}
entries=sorted([i for i in infos if i.filename.startswith('archive/data/') and i.filename.rsplit('/',1)[1] in keys],key=lambda i:i.header_offset)
assert len(entries)==len(keys)
reused={}
if args.reuse_gradual:
 assert args.variant=='direct'
 import torch
 original=torch.load(out/'pardom_gradual_rgb_state.pt',map_location='cpu',mmap=True,weights_only=True)['state_dict']
 by_key={v['storage']['key']:(name,v) for name,v in state.items()}
 for item in entries:
  key=item.filename.rsplit('/',1)[1];name,v=by_key[key];candidate=original.get(name)
  if candidate is None or v['offset']!=0 or not candidate.is_contiguous() or list(candidate.shape)!=list(v['size']) or candidate.numel()*4!=item.file_size:continue
  if zlib.crc32(candidate.numpy().tobytes())&0xffffffff==item.CRC:reused[key]=candidate.reshape(-1)
 print(f'Reusing {len(reused)} source-CRC-matched tensors',flush=True)
# Local records including headers are contiguous until the next ZIP member.
all_offsets=sorted(i.header_offset for i in infos)+[z.start_dir]
next_offset=dict(zip(all_offsets,all_offsets[1:]))
intervals=[]
for i in entries:
 if i.filename.rsplit('/',1)[1] in reused:continue
 start,end=i.header_offset,next_offset[i.header_offset]
 if intervals and intervals[-1][1]==start:intervals[-1][1]=end
 else:intervals.append([start,end])
chunks=[]
for start,end in intervals:
 for a in range(start,end,8*1024*1024):chunks.append([a,min(a+8*1024*1024,end)])
model_bytes=sum(i.file_size for i in entries)
manifest={'url':URL,'etag':etag,'source_bytes':total,'model_storage_bytes':model_bytes,'tensors':len(state),'storage_entries':len(entries),'transfer_bytes':sum(b-a for a,b in chunks),'chunks':len(chunks),'metadata_sha256':hashlib.sha256(meta).hexdigest(),'optimizer_excluded':True,'reused_storage_entries':len(reused),'reused_storage_bytes':sum(t.numel()*4 for t in reused.values())}
(report/'weight_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
if args.metadata_only:raise SystemExit(0)
sparse=out/f'{args.variant}_model_ranges.partial.zip';progress=out/f'{args.variant}_model_ranges.progress.json';done=set()
memory_chunks={}
if not args.memory_transfer and progress.exists():
 saved=json.loads(progress.read_text());assert saved['etag']==etag;done=set(saved['done'])
used=int(subprocess.check_output(['du','-sB1',str(ROOT)],text=True).split()[0]);remaining=sum(b-a for j,(a,b) in enumerate(chunks) if j not in done)
projected=used+model_bytes+1_000_000_000+(0 if args.memory_transfer else remaining)
if projected>json.loads((ROOT/'work/configs/resource_limits.json').read_text())['project_disk_bytes']:raise RuntimeError('projected download + final weights exceeds 300GB')
if args.memory_transfer:
 available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
 if available < 2*model_bytes+4_000_000_000:raise RuntimeError('insufficient RAM for memory transfer')
 fd=None
else:
 fd=os.open(sparse,os.O_CREAT|os.O_RDWR,0o600);os.ftruncate(fd,total)
 for start,end in [(0,len(meta)+4096),(z.start_dir,total)]:os.pwrite(fd,fetch(start,end-1),start)
manifest.update(memory_transfer=args.memory_transfer,projected_project_peak_bytes=projected)
(report/'weight_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
lock=threading.Lock()
def save_progress():
 if args.memory_transfer:return
 temp=progress.with_suffix('.tmp');temp.write_text(json.dumps({'etag':etag,'done':sorted(done)}));temp.replace(progress)
def worker(j):
 a,b=chunks[j]
 for attempt in range(3):
  try:data=fetch(a,b-1);break
  except Exception:
   if attempt==2 or time.monotonic()>deadline:raise
 if args.memory_transfer:memory_chunks[j]=data
 else:os.pwrite(fd,data,a)
 with lock:done.add(j);save_progress()
 return len(data)
completed=0
try:
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
  pending={pool.submit(worker,j) for j in range(len(chunks)) if j not in done}
  while pending:
   ready,pending=concurrent.futures.wait(pending,timeout=30,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in ready:completed+=f.result()
   elapsed=time.monotonic()-t0
   if ready and len(done)%16==0:print(f'{len(done)}/{len(chunks)} chunks; {completed/1e9:.3f} GB this run; {elapsed:.1f}s',flush=True)
   if time.monotonic()>deadline:
    for f in pending:f.cancel()
    raise TimeoutError('download time budget reached; completed chunks retained')
finally:
 if fd is not None:os.close(fd)
# Verify each original storage before interpreting it. Optimizer bytes remain absent.
import numpy as np, torch
storage=dict(reused)
import bisect
chunk_starts=[a for a,b in chunks]
def read_range(start,n):
 if not args.memory_transfer:
  stream.seek(start);return stream.read(n)
 pieces=[];end=start+n;j=max(0,bisect.bisect_right(chunk_starts,start)-1)
 while start<end:
  a,b=chunks[j];assert a<=start<b
  finish=min(end,b);pieces.append(memory_chunks[j][start-a:finish-a]);start=finish;j+=1
 return b''.join(pieces)
stream=None if args.memory_transfer else sparse.open('rb')
try:
 for i in entries:
  if i.filename.rsplit('/',1)[1] in reused:continue
  h=struct.unpack('<4s5H3I2H',read_range(i.header_offset,30));assert h[0]==b'PK\x03\x04' and i.compress_type==0
  raw=read_range(i.header_offset+30+h[-2]+h[-1],i.file_size)
  assert zlib.crc32(raw)&0xffffffff==i.CRC,i.filename
  storage[i.filename.rsplit('/',1)[1]]=torch.from_numpy(np.frombuffer(raw,dtype='<f4').copy())
finally:
 if stream:stream.close()
memory_chunks.clear()
sd=collections.OrderedDict((name,torch.as_strided(storage[v['storage']['key']],tuple(v['size']),tuple(v['stride']),v['offset'])) for name,v in state.items())
temp_final=final.with_suffix('.writing');torch.save({'state_dict':sd},temp_final)
temp_final.replace(final)

h=hashlib.sha256()
with final.open('rb') as stream:
 for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
manifest.update(complete=True,all_storage_crc_verified=True,output_sha256=h.hexdigest(),output_bytes=final.stat().st_size,elapsed_s=time.monotonic()-t0)
(report/'weight_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
# Remove only this script's disposable sparse transfer file after verified conversion.
if not args.memory_transfer:sparse.unlink();progress.unlink()
print('Verified inference-only weights complete',flush=True)
