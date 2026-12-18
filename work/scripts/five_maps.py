"""Official CARLA 0.9.15 map pack. Immutable base, project-local asset overlay."""
from pathlib import Path
import concurrent.futures,requests,time,json,hashlib,subprocess,tarfile,os,shutil
root=Path.cwd()
def budget(extra):
    used=int(subprocess.check_output(['du','-sB1','.']).split()[0])
    assert used+extra<json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']
    assert shutil.disk_usage(root).free>extra
url='https://downloads.carlasim.com/Linux/AdditionalMaps_0.9.15.tar.gz'
n=7375946087
etag='"5dfe146d8268729ab957c084488795b8-110"'
archive=Path('data/carla/packages/AdditionalMaps_0.9.15.tar.gz')
budget(160_000_000_000 if not archive.exists() else 150_000_000_000)
parts=archive.parent/'additional_ranges'
parts.mkdir(exist_ok=True)
chunk=64*1024*1024
def fetch(i):
    lo=i*chunk
    hi=min(n,lo+chunk)-1
    marker=parts/str(i)
    if marker.exists() and hashlib.md5(os.pread(fd,hi-lo+1,lo)).hexdigest()==marker.read_text():
        return marker.read_text()
    for trial in range(5):
        try:
            with requests.get(url,headers={'Range':f'bytes={lo}-{hi}','If-Match':etag},stream=True,timeout=(30,120)) as r:
                r.raise_for_status()
                assert r.status_code==206 and r.headers['Content-Range']==f'bytes {lo}-{hi}/{n}' and r.headers['ETag']==etag
                pos=lo
                h=hashlib.md5()
                for block in r.iter_content(256*1024):
                    assert pos+len(block)<=hi+1
                    assert os.pwrite(fd,block,pos)==len(block)
                    h.update(block)
                    pos+=len(block)
                assert pos==hi+1
                marker.write_text(h.hexdigest())
                return h.hexdigest()
        except Exception:
            if trial==4:raise
            time.sleep(3)
fd=os.open(archive,os.O_RDWR|os.O_CREAT,0o644)
with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
    hashes=list(pool.map(fetch,range((n+chunk-1)//chunk)))
os.close(fd)
assert archive.stat().st_size==n
assert '"'+hashlib.md5(bytes.fromhex(''.join(hashes))).hexdigest()+'-'+str(len(hashes))+'"'==etag
print('Downloaded',flush=True)
with archive.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
with tarfile.open(archive,'r:gz') as t:
    members=t.getmembers()
    total=sum(m.size for m in members)
    print('bytes',total,'maps',[m.name for m in members if m.name.endswith('.umap')][:24],flush=True)
    budget(total+120_000_000_000)
    dest=root/'upstream/carla-0.9.15-extra'
    dest.mkdir(exist_ok=False)
    base=root/'upstream/carla-0.9.15/CarlaUE4/Content'
    shutil.copytree(base,dest/'CarlaUE4/Content',copy_function=os.link)
    add=[]
    for m in members:
        p=(dest/m.name).resolve()
        assert p.is_relative_to(dest) and (m.isfile() or m.isdir())
        if not p.exists() and m.isfile():
            add.append(m)
    t.extractall(dest,members=add,filter='data')
Path('reports/g3_five/maps.json').write_text(json.dumps(dict(url=url,sha256=digest,etag=etag,bytes=n,
    uncompressed=total,added=len(add),towns=[m.name for m in add if m.name.endswith('.umap') and 'Opt' not in m.name][:20]),indent=2)+'\n')
