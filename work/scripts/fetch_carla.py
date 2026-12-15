"""Pinned official CARLA package: resumable validated ranges, project-only files."""
from pathlib import Path
import concurrent.futures,requests,time,json,hashlib,subprocess
root=Path(__file__).resolve().parents[2];dest=root/'data/carla/packages';dest.mkdir(parents=True,exist_ok=True)
url='https://downloads.carlasim.com/Linux/CARLA_0.9.15.tar.gz';n=8386636048;etag='"29655993c45e331cbfc5e36ee10d5a52-125"';chunk=64*1024*1024;start=time.monotonic()
assert int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])+80_000_000_000<300_000_000_000
parts=dest/'parts';parts.mkdir(exist_ok=True)
def fetch(i):
 lo=i*chunk;hi=min(n,lo+chunk)-1;p=parts/f'{i:04d}'
 if p.exists() and p.stat().st_size==hi-lo+1:return
 for attempt in range(4):
  try:
   r=requests.get(url,headers={'Range':f'bytes={lo}-{hi}','If-Match':etag},stream=True,timeout=(20,120));r.raise_for_status()
   assert r.status_code==206 and r.headers['Content-Range']==f'bytes {lo}-{hi}/{n}' and r.headers['ETag']==etag
   payload=r.content;assert len(payload)==hi-lo+1
   p.write_bytes(payload);r.close();print(f'part {i} complete',flush=True);return
  except Exception:
   if attempt==3:raise
   time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:list(ex.map(fetch,range((n+chunk-1)//chunk)))
out=dest/'CARLA_0.9.15.tar.gz';h=hashlib.sha256()
with out.open('wb') as f:
 for p in sorted(parts.iterdir()):
  with p.open('rb') as src:
   while b:=src.read(8*1024*1024):f.write(b);h.update(b)
assert out.stat().st_size==n
(root/'reports/g3_carla/setup/package.json').write_text(json.dumps({'url':url,'bytes':n,'etag':etag,'sha256':h.hexdigest(),'elapsed_s':time.monotonic()-start,'range_parts_retained':True},indent=2)+'\n')
print('COMPLETE',h.hexdigest(),flush=True)
